"""Link generated C for the accelerator CPU using the hardware checkout's RAM layout.

The CPU shares its 32 KiB between code, static data and the stack. A flat
binary omits NOLOAD sections, so the limit is checked against the ELF too.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from ..errors import LoweringError

RAM_BYTES = 32 * 1024
RAM_BASE = 0x80000000
RAM_IMAGE = 'accel_cpu.v_toplevel_logic_ram_symbol{}.bin'


def hardware_root(hw_root: Path | None = None) -> Path:
    """Locate external startup files and board headers only on demand."""
    configured = hw_root if hw_root is not None else os.environ.get('DATAFLOW_HW_ROOT')
    if configured:
        root = Path(configured).expanduser().resolve()
        if not root.is_dir():
            raise LoweringError(f'missing hardware directory {root}, check hw_root or DATAFLOW_HW_ROOT')
        return root
    for parent in Path(__file__).resolve().parents:
        if parent.name == 'sw' and (parent.parent / 'hw').is_dir():
            return parent.parent / 'hw'
    raise LoweringError('set DATAFLOW_HW_ROOT or pass hw_root pointing to the hardware directory')


@dataclass(frozen=True, slots=True)
class Firmware:
    """Published build products and measured bytes, inclusive of linker padding."""

    elf: Path
    binary: Path
    map_file: Path
    asm: Path
    lanes: tuple[Path, ...]
    image_bytes: int
    text_bytes: int
    bss_bytes: int
    stack_bytes: int
    ram_bytes: int
    free_bytes: int


def find_prefix(prefix: str | None = None) -> str:
    """Honor an explicit toolchain, then try PATH and the Vitis installation."""
    chosen = prefix if prefix is not None else os.environ.get('RISCV_PREFIX')
    candidates = [chosen] if chosen is not None else [
        'riscv64-unknown-elf-', 'riscv32-unknown-elf-',
        str(Path.home() / 'AMDTools/2025.2/Vitis/gnu/riscv/lin/bin/riscv64-unknown-elf-'),
    ]
    for candidate in candidates:
        if all(shutil.which(candidate + name) for name in ('gcc', 'objcopy', 'objdump')):
            return candidate
    raise LoweringError(f'no RV32 gcc, objcopy and objdump for {candidates}, set RISCV_PREFIX')


def _run(exe: str, *args: str) -> str:
    result = subprocess.run([exe, *args], capture_output=True, text=True)
    if result.returncode:
        raise LoweringError(f'{exe} failed ({result.returncode})\n{result.stderr.strip()}')
    return result.stdout


def _measure(elf: Path, prefix: str) -> tuple[int, int, int, int]:
    """Read VMA high water mark including alignment, BSS and reserved stack."""
    lines = _run(prefix + 'objdump', '-h', '-t', str(elf)).splitlines()
    end = RAM_BASE
    symbols: dict[str, int] = {}
    text = 0
    for i, line in enumerate(lines):
        fields = line.split()
        if len(fields) >= 7 and fields[0].isdigit() and 'ALLOC' in lines[i + 1]:
            length, start = int(fields[2], 16), int(fields[3], 16)
            if start < RAM_BASE:
                raise LoweringError(f'allocated section {fields[1]} below CPU RAM')
            if fields[1] == '.text':
                text = length
            end = max(end, start + length)
        elif len(fields) >= 5 and fields[-1] in {
            '_start', '__stack_top', '__stack_bottom', '__bss_start', '__bss_end',
        }:
            symbols[fields[-1]] = int(fields[0], 16)
    try:
        stack = symbols['__stack_top'] - symbols['__stack_bottom']
        bss = symbols['__bss_end'] - symbols['__bss_start']
        start = symbols['_start']
    except KeyError as exc:
        raise LoweringError(f'firmware missing linker symbol {exc}') from exc
    if start != RAM_BASE or text <= 0 or stack <= 0 or end < symbols['__stack_top']:
        raise LoweringError('linked RAM layout disagrees with accelerator CPU startup')
    return text, bss, stack, end - RAM_BASE


def build_firmware(
    source: Path, out_dir: Path, *, include_dirs: Sequence[Path] = (),
    defines: Sequence[str] = (), optimize: str = 's', prefix: str | None = None,
    hw_root: Path | None = None, ram_bytes: int = RAM_BYTES, lto: bool = False,
) -> Firmware:
    """Link an int main(void) translation unit, then publish ELF, map, ASM and RAM images.

    Include paths and defines are passed individually to GCC, e.g.
    defines=('QWEN35_CFG_HEADER="model.h"',). A tighter ram_bytes constrains
    utilization without changing physical RAM size or simulator image length.
    """
    if not 0 < ram_bytes <= RAM_BYTES:
        raise LoweringError(f'RAM budget must be in 1..{RAM_BYTES} bytes')
    if optimize not in ('0', '1', '2', '3', 's', 'z'):
        raise LoweringError(f'unknown optimization level {optimize!r}')
    source, out_dir = Path(source).resolve(), Path(out_dir).resolve()
    hw = hardware_root(hw_root)
    firmware = hw / 'cpu/firmware'
    system = hw / 'cases/system'
    for path in (source, firmware / 'crt0.S', firmware / 'link.ld'):
        if not path.is_file():
            raise LoweringError(f'missing firmware build input {path}')
    prefix = find_prefix(prefix)
    includes = (out_dir, *include_dirs, system / 'common', system, system / 'e2e')
    out_dir.mkdir(parents=True, exist_ok=True)
    # Keep a failed link or objcopy from publishing a partially updated image.
    with TemporaryDirectory(prefix='.rv32-', dir=out_dir) as tmp:
        stage = Path(tmp)
        elf, binary, map_file, asm = (
            stage / (source.stem + ext) for ext in ('.elf', '.bin', '.map', '.asm')
        )
        lanes = tuple(stage / RAM_IMAGE.format(i) for i in range(4))
        _run(
            prefix + 'gcc', '-march=rv32i', '-mabi=ilp32', '-O' + optimize, '-g',
            '-ffreestanding', '-fno-builtin', '-fno-common', '-fno-pic', '-msmall-data-limit=0',
            '-Wall', '-Wextra', '-Werror', '-ffunction-sections', '-fdata-sections',
            *(['-flto'] if lto else []), '-nostdlib', '-nostartfiles', '-Wl,--gc-sections',
            '-Wl,--build-id=none', '-T', str(firmware / 'link.ld'),
            '-Xlinker', '-Map', '-Xlinker', str(map_file),
            *(f'-I{directory}' for directory in includes), *(f'-D{define}' for define in defines),
            str(firmware / 'crt0.S'), str(source), '-lgcc', '-o', str(elf),
        )
        text, bss, stack, used = _measure(elf, prefix)
        if used > ram_bytes:
            raise LoweringError(
                f'firmware requires {used} bytes of RAM including {stack} bytes of stack '
                f'and {bss} bytes of BSS, budget {ram_bytes}'
            )
        _run(prefix + 'objcopy', '-O', 'binary', str(elf), str(binary))
        image = binary.read_bytes()
        if not text <= len(image) <= used:
            raise LoweringError(f'flat image size {len(image)} inconsistent with {used}-byte RAM span')
        asm.write_text(_run(prefix + 'objdump', '-d', str(elf)), encoding='utf-8')
        padded = image.ljust(RAM_BYTES, b'\0')
        for lane, path in enumerate(lanes):
            path.write_text(''.join(f'{b:08b}\n' for b in padded[lane::4]), encoding='ascii')
        for path in (elf, binary, map_file, asm, *lanes):
            path.replace(out_dir / path.name)
    return Firmware(
        out_dir / elf.name, out_dir / binary.name, out_dir / map_file.name, out_dir / asm.name,
        tuple(out_dir / p.name for p in lanes), len(image), text, bss, stack, used, ram_bytes - used,
    )
