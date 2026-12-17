"""Raw E6, FA and LA lookup tables for the special-vpu RTL profile."""
from functools import cache
from hashlib import sha256
from importlib.resources import files


_DIGESTS = {
    "e6_sfu_gelu.mem": "f59d28ab8e004d5e752c1806a51549cee0ab3461d7d70e92291b849366ea28bb",
    "e6_rr.mem": "828414ff1534c7194171b0ca18d6611ce0ba718b50e451b4ef718168ce802007",
    "e6_sfu.mem": "f15ad395caecf54ffeff0fe8036b343549e9870c1c01b972ff1d31950f08bbfa",
    "fa_exp2.mem": "32c10ff6c4e6c2c1ef08d4b87fbf93acc623cc4624aa6483d5b6ce22daa1454a",
    "la_head.mem": "1ae8128e65c95b32245af39b399ebf60fa8c4b64a8745d356fa58ed129091819",
}


@cache
def load_rom(name: str) -> tuple[int, ...]:
    """Load only on first use. A different table defines a different machine."""
    expected = _DIGESTS[name]
    source = files("dataflow_dsl.numeric").joinpath("tables", name)
    data = source.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected contents for {name}")
    return tuple(int(line, 16) for line in data.split())
