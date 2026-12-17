/* accel_llm_hw register map for the system tests' firmware: the MMIO blocks, command offsets and
 * field encodings of doc/interface/registers.md. The *_WORD macros build register words from constants at
 * compile time; firmware ORs in only the fields it knows at run time (lane_last, PUSH numbers,
 * addresses, lengths). */
#ifndef ACCEL_H
#define ACCEL_H

#include <stdint.h>

#define HOST_BASE 0xf0002000u
#define CMD_BASE 0xf0008000u

/* Host registers, in words from HOST_BASE. */
#define HOST_STATUS 0x001u
#define HOST_PAST_SEQ_LEN 0x002u
#define HOST_TOKEN_SIZE 0x003u
#define HOST_RUN_FLAGS 0x004u
#define HOST_DONE 0x005u
#define HOST_MBOX0 0x008u
#define HOST_MBOX1 0x009u
#define HOST_MBOX2 0x00Au
#define HOST_MBOX3 0x00Bu
#define HOST_DBG_CTRL 0x010u
#define HOST_DBG_SEL 0x011u
#define HOST_DBG_DATA 0x012u
#define HOST_DBG_INFO 0x013u
#define HOST_TOKEN_BASE 0x200u

/* Command offsets, in words from CMD_BASE. */
#define RD_ROUTE 0x00u
#define RD_ADDR_LO 0x01u
#define RD_ADDR_HI 0x02u
#define RD_LEN 0x03u
#define WR_ROUTE 0x04u
#define WR_ADDR_LO 0x05u
#define WR_ADDR_HI 0x06u
#define WR_LEN 0x07u
#define DMA_FENCE 0x08u
#define ARGMAX_VAL 0x0Au
#define ARGMAX_RES0 0x0Bu
#define ARGMAX_RES1 0x0Cu
#define ARGMAX_RES2 0x0Du
#define ARGMAX_RES3 0x0Eu
#define ARGMAX_RES(lane) (ARGMAX_RES0 + (lane))
#define ARGMAX_DONE_BIT (1u << 31)
#define ARGMAX_IDX_MASK 0x00FFFFFFu
#define ARGMAX_DONE_MASK(lanes) ((((1u << (lanes)) - 1u)) << 16)
#define GEMM_KN 0x40u
#define GEMM_CTRL 0x41u
#define ACT_RANGE 0x50u
#define ACT_CMD 0x51u
#define META_RANGE 0x70u
#define META_CMD 0x71u

/* rd_route: kind, and log2 of the data beats per pack. */
#define KIND_WKV 0u
#define KIND_WPACK 1u
#define KIND_KPACK 2u
#define KIND_ACT 3u
#define KIND_META 4u
#define KIND_STATE 5u
#define ROUTE_WORD(kind, n) ((kind) | (n) << 3)
#define PACK_LOG2 4u /* weight packs of 16 data beats */
#define WR_SRC_ACT 0u

/* GEMM. AXPY: K is the token count; its V is INT8. */
#define WFMT_INT4 0u
#define WFMT_INT8 1u
#define KN_WORD(k, n) ((k) | (n) << 16)
#define GEMM_CTRL_WORD(wfmt, tag) ((wfmt) << 9 | (tag) << 16) /* | lane_last */
#define GEMM_AXPY_WORD(tag) (1u << 8 | WFMT_INT8 << 9 | (tag) << 16) /* | lane_last */

/* ActBuf and MetaBuf ranges: base, len, lane_last (OR in RANGE_LANES at run time). */
#define RANGE_WORD(base, len) ((base) | ((len) - 1u) << 13)
#define RANGE_LANES(lane_last) ((lane_last) << 26)

/* How many VPU lanes this image drives: p_m of the hardware it is built for. One definition for
 * the whole firmware, because a sublayer that disagrees with another about the lane count writes
 * ranges for a machine that is not there. Pass -DACCEL_LANES=<n> to build for another machine;
 * four is the default when the board does not specify its width.
 * The CPU is rv32i with no M extension, so a division or a modulo by this is a libcall and not a
 * shift once it stops being a power of two. Firmware counts and compares instead. */
#ifndef ACCEL_LANES
#define ACCEL_LANES 4u
#endif

/* act_cmd (| ACT_NEED(push) at run time). */
#define CTX_LD 0u
#define CTX_VW0 1u
#define CTX_VW1 2u
#define CTX_GEMM 3u
#define CTX_ST 4u
#define CTX_VR 5u
#define WAIT_NONE 0u
#define WAIT_CHASE 1u
#define WAIT_DONE 2u
#define SRC_LD 0u
#define SRC_VW0 1u
#define SRC_VW1 2u
#define SCALE_NONE 0u
#define SCALE_QACT 1u
#define SCALE_KV 3u
#define MODE_DOT 0u
#define MODE_AXPY_PAIR 1u
#define VW_ILV 1u
#define ST_E8 1u
#define ACT_CMD_WORD(ctx, wait, src, scale, mode, blk) \
    ((ctx) | (wait) << 3 | (src) << 5 | (scale) << 15 | (mode) << 17 | (blk) << 25)
#define ACT_NEED(push) (((push) & 0xffu) << 7)

/* meta_cmd (| META_NEED(push) at run time). MetaBuf is one channel now: ctx 2 is the only POP
 * and ctx 3 is dropped at the head of the queue, so a run of POPs reaches the lanes in the order
 * it was issued and must be issued in the order the instructions consume it. */
#define META_PUSH_WIDE 0u
#define META_PUSH_NARROW 1u
#define META_POP 2u
#define META_SRC_WIDE 0u
#define META_SRC_NARROW 1u
#define META_BROADCAST 0u
#define META_SEGMENT 1u
#define META_CMD_WORD(ctx, wait, src, dest, repeat) \
    ((ctx) | (wait) << 2 | (src) << 4 | (dest) << 13 | ((repeat) - 1u) << 14)
/* A SEGMENT of one contiguous row per lane. The row has 1 .. 8 groups of 64
 * elements. The range counts all rows together. Available on p_m > 4. */
#define META_ROWS(width) (1u << 22 | (((width) / 64u - 1u) << 23))
#define META_NEED(push) (((push) & 0xffu) << 5)

/* Sizes in DDR: an ActBuf LD QACT row of k values (scale words, then k int16), and the INT4
 * weight packs of a k x n DOT (16 data beats and a scale beat each). */
#define QACT_ROW_BYTES(k) (((k) + 511u) / 512u * 16u + 2u * (k))
#define WPACK_BYTES(k, n) ((k) / 64u * ((n) / 4u) / 16u * 17u * 128u)

/* The ST block (2^blk words) that holds a row of n elements, so the rows leave in order. */
#define ROW_BLK(n) ((n) / 8u > 1u ? 32u - (uint32_t)__builtin_clz((n) / 8u - 1u) : 0u)

/* ActBuf commands the tests share (OR in ACT_NEED(push) where they wait). */
#define CMD_LD_QACT ACT_CMD_WORD(CTX_LD, WAIT_NONE, 0u, SCALE_QACT, 0u, 0u)
#define CMD_POP_DOT(wait, src) ACT_CMD_WORD(CTX_GEMM, wait, src, SCALE_QACT, MODE_DOT, 0u)
#define CMD_VW0(scale) ACT_CMD_WORD(CTX_VW0, WAIT_NONE, 0u, scale, 0u, 0u)
#define CMD_ST(wait, src, scale, mode, blk) ACT_CMD_WORD(CTX_ST, wait, src, scale, mode, blk)

#define CMD_ST_KV_SCALE(group, slot) CMD_ST(WAIT_DONE, SRC_VW0, SCALE_KV, group, slot)

#define CMD_VW1_ILV ACT_CMD_WORD(CTX_VW1, WAIT_NONE, 0u, SCALE_NONE, VW_ILV, 0u)
#define CMD_POP_AXPY(wait) ACT_CMD_WORD(CTX_GEMM, wait, SRC_VW1, SCALE_NONE, MODE_AXPY_PAIR, 0u)

/* MetaBuf commands (OR in META_NEED(push)): PUSHes, and POPs of a wide or a narrow PUSH's data. */
#define META_WIDE_PUSH META_CMD_WORD(META_PUSH_WIDE, WAIT_NONE, 0u, 0u, 1u)
#define META_NARROW_PUSH META_CMD_WORD(META_PUSH_NARROW, WAIT_NONE, 0u, 0u, 1u)
#define META_POP_WIDE(ch, dest, repeat) META_CMD_WORD(ch, WAIT_DONE, META_SRC_WIDE, dest, repeat)
#define META_POP_NARROW(ch, dest, repeat) META_CMD_WORD(ch, WAIT_DONE, META_SRC_NARROW, dest, repeat)

/* ---- VPU (doc/interface/registers.md section 7, block 0x80) -------------------------------------------
 * One 32-bit instruction stream per lane. Four sticky registers carry the addresses a class
 * needs; writing vpu_inst snapshots them and pushes the instruction into that lane's 16-deep
 * queue. A lane numbered above lane_mask drops what it is given and never back-pressures, so
 * decode leaves the mask at 0 and only the attention head distribution raises it.
 *
 * The queue is what makes the VPU hide behind GEMM: an instruction whose P is dot_in waits on
 * the Stream, not on the CPU, so the firmware programs a head while GEMM is still on the one
 * before it. Issue the VPU program first and the GEMM command after it, always.
 *
 * Offsets, as registers.md section 7 lists them. The old VpuBuf block (0x60) and flash_pos /
 * flash_commit are gone: the instruction says what the row is. Note 0x84 used to be
 * argmax_clear and is now the instruction commit, so a stale write is not a no-op. */
#define VPU_LANE_MASK 0x80u
#define VPU_VRF_RW0 0x81u
#define VPU_VRF_R1 0x82u
#define VPU_AUX_PARAM 0x83u
#define VPU_INST 0x84u
#define VPU_GDN_STATE 0x85u
#define VPU_CLEAR 0x86u

/* lane_last is the mask the heads run under. vpu_state_in reads only the head count: it used to
 * space a head whose lane_last had dropped behind the previous head's drain, and that spacing is
 * gone (the field stays so the word keeps its shape and the firmware its call). Narrowing the
 * mask with a head still in a lane is a system contract now; vpu_lane.sv reports the collision
 * in simulation if it is ever broken. */
#define GDN_STATE_WORD(heads, lane_last) ((lane_last) | ((heads) - 1u) << 8)
#define VPU_CLEAR_ERR 1u
#define VPU_CLEAR_ARGMAX 2u

/* vrf_rw0 [11:0] r0_base, [23:12] w0_base, [24] r0 stride2, [25] w0 stride2; vrf_r1 [11:0]
 * r1_base, [12] r1 stride2.
 *
 * Every base is masked to its twelve bits. The register file is 4096 words, so a base that does
 * not fit is never a base; what does arrive wider is an ActBuf address parked in the field an
 * instruction does not read -- vpu_fa_gate's gate with SP_ACT is the one in the tree -- and
 * without the mask its bit 12 lands in w0_base and moves the write by one element. */
#define VRF_RW0_WORD(r0, w0) (((r0) & 0xfffu) | ((w0) & 0xfffu) << 12)
#define VRF_RW0_S2(r0, w0, r0s2, w0s2) \
    (((r0) & 0xfffu) | ((w0) & 0xfffu) << 12 | (r0s2) << 24 | (w0s2) << 25)
#define VRF_R1_WORD(r1) ((r1) & 0xfffu)
#define VRF_R1_S2(r1, r1s2) (((r1) & 0xfffu) | (r1s2) << 12)

/* Instruction classes (bits 31:29). */
#define VCLS_VEC 0u
#define VCLS_QUANT 1u
#define VCLS_MAX 2u
#define VCLS_FA 3u
#define VCLS_LA 4u
#define VCLS_BARRIER 5u
#define VCLS_RING 6u

/* The sixteen data-path templates, in the order of spec_final.md section 4.1. */
#define T_ADD_Q 0u
#define T_ADD_C 1u
#define T_SUB_C 2u
#define T_PASS 3u
#define T_MUL_C 4u
#define T_MUL_Q 5u
#define T_NORM 6u
#define T_MUL_ADD 7u
#define T_ROPE 8u
#define T_SFU_SIG 9u
#define T_SFU_DECAY 10u
#define T_SILU 11u
#define T_SILU_L2 12u
#define T_SOFTPLUS_MUL 13u
#define T_UG 14u
#define T_COPY_C 15u

/* Entrance streams and write-back routes of CLS_VEC. */
#define SP_DOT 0u
#define SP_ACT 1u
#define SP_VRF 2u
#define SP_CONV 3u
#define SQ_VRF 0u
#define SQ_ACT 1u
#define SQ_FA 2u
/* The same ActBuf read as SQ_ACT, widened from E6M9. It says the row this instruction reads is
 * E6M9, not that only Q widens: P and Q read the one ActBuf port, so both entrances take the row
 * widened and a template that reads P (T_PASS) gets it too. VD_ACT_E9 below says a row is E6M9 at
 * both ends of ActBuf and widens the read as well; use SQ_ACT_E9 for a row that is E6M9 only on the
 * way in -- it came back from a DDR pool and this instruction puts it in the register file, so
 * its write-back cannot be the one that says what format it was read in. */
#define SQ_ACT_E9 3u
#define SC_META 0u
#define SC_SCALAR 1u
#define SC_MOE 2u
#define VD_NONE 0u
#define VD_VRF 1u
#define VD_ACT 2u
#define VD_SCALAR 3u
#define VD_MOE 4u
#define VD_VRF_ACT 5u
#define VD_VRF_CONV 6u
/* ActBuf in E6M9, both ways: the row this instruction reads at SQ_ACT and the row it writes to
 * VW0 are 16-bit E6M9 sign-extended into ActBuf's 18-bit slots, not the E6M11 everything else in
 * ActBuf holds. Use it for a row that goes out to DDR and comes back -- prefill's MoE parks a
 * token's running sum there between expert batches -- because ActBuf's DDR path sends the low 16
 * bits of the word and sign-extends them on the way in, which returns an E6M11 value only when
 * its sign and top two exponent bits agree. An exponent field of 31, the bias, comes back as 63,
 * the encoding the adder flags, so the error reads as a lane fault, not as a wrong number. */
#define VD_ACT_E9 7u

/* acc_mode: the reciprocal that follows is rsqrt for all but SUM, which takes 1/d. */
#define ACC_MEAN 0u
#define ACC_SUM_EPS 1u
#define ACC_SCALE_N 2u
#define ACC_SUM 3u

/* Quantiser variants and destinations. */
#define QV_DYN_I14 0u
#define QV_DYN_I8 1u
#define QV_FIX_F17 2u
#define QV_FIX_F20 3u
#define QD_ACT 0u
#define QD_VRF 1u
#define QD_LA 2u

#define MAX_TOPK 1u
#define MAX_ARGMAX 2u
#define LA_LOAD 0u
#define LA_HEAD_PAIR 1u
#define RING_OFF 0u
#define RING_DIST 1u
#define RING_GATHER 2u

/* Barrier events (spec_final.md section 3.2(5)). */
#define BAR_VEC_WB_DRAIN (1u << 0)
#define BAR_QUANT_DONE (1u << 1)
#define BAR_SCALAR_VALID (1u << 2)
#define BAR_FA_DEN_DONE (1u << 3)
#define BAR_FA_O_DONE (1u << 4)
#define BAR_FA_IDLE (1u << 5)
#define BAR_LA_LOAD_DONE (1u << 6)
#define BAR_LA_CORE0_DONE (1u << 7)
#define BAR_LA_CORE1_DONE (1u << 8)
#define BAR_LA_SCAN_IDLE (1u << 9)

/* The instruction words. len is the element count, not len - 1: every caller passes a length,
 * so the subtraction belongs here once. With constant arguments each of these folds to one
 * immediate, which is why an operator costs the two or three stores section 3.3 counts.
 * cases/system/common/check_isa.py checks them against lane_model.py's encoders. */
#define VI_VEC(tmpl, len, p, q, c, dst, acc, amax, srel, wwb)                             \
    ((VCLS_VEC << 29) | ((tmpl) << 25) | (((len) - 1u) << 14) | ((p) << 12) | ((q) << 10) \
     | ((c) << 8) | ((dst) << 5) | ((acc) << 3) | ((amax) << 2) | ((srel) << 1) | (wwb))
#define VI_QUANT(variant, len, dst, use_factor, srel, wwb, amp)                               \
    ((VCLS_QUANT << 29) | ((variant) << 27) | ((use_factor) << 26) | ((srel) << 25)           \
     | (((len) - 1u) << 14) | ((dst) << 12) | ((wwb) << 11) | ((amp) << 10))
#define VI_MAX(mode, len, p, w0_base, last_chunk)                                    \
    ((VCLS_MAX << 29) | ((mode) << 27) | ((last_chunk) << 26) | ((p) << 24)          \
     | (((len) - 1u) << 12) | (w0_base))
/* repeat - 1 is an eight-bit field (vpu_lane_inst.sv reads iq_inst[16:9]), so one block
 * command covers at most VI_FA_MAX_REPEAT blocks and a larger run of history has to be issued
 * as several commands -- see vpu_fa_run, which does the splitting. A repeat past the field
 * does not saturate, it carries into count. */
#define VI_FA_MAX_REPEAT 256u
#define VI_FA(count, repeat, causal, last)                                           \
    ((VCLS_FA << 29) | ((last) << 28) | ((causal) << 27) | (((count) & 0x3ffu) << 17) \
     | ((((repeat) - 1u) & 0xffu) << 9))
/* VI_FA[8:7] = 00 D256 (legacy), 10 D128, 01 D512, 11 reserved.
 * The D512 command requires a bitstream with FA_MAX_DIM=512. */
#define VI_FA_DIM(count, repeat, causal, last, dim)                                  \
    (VI_FA(count, repeat, causal, last) |                                             \
     (((dim) == 128u ? 2u : (dim) == 256u ? 0u : (dim) == 512u ? 1u : 3u) << 7))
#define VI_LA_LOAD(len, r1_base, wwb) \
    ((VCLS_LA << 29) | (LA_LOAD << 27) | ((wwb) << 26) | (((len) - 1u) << 15) | (r1_base))
#define VI_LA_HEAD(core0, core1) \
    ((VCLS_LA << 29) | (LA_HEAD_PAIR << 27) | ((core1) << 12) | (core0))
#define VI_BARRIER(mask) ((VCLS_BARRIER << 29) | (mask))
/* lanes_m1 is three bits and they are not adjacent: the low two sit at [26:25] and the top one
 * at [24], which this class leaves free, because [27] was already the mode when the ring only
 * had to reach four lanes. vpu_lane_issue reads it that way; a plain shift by 25 puts the top
 * bit on the mode instead and every lane reads a four-lane ring. Three bits is the ceiling --
 * see the static assert on the decode lane count in full_attention/attention.h. */
#define VI_RING(mode, lanes_m1)                                                      \
    ((VCLS_RING << 29) | ((mode) << 27) | (((lanes_m1) & 3u) << 25)                   \
     | ((((lanes_m1) >> 2) & 1u) << 24))

/* The command block's address in one register, so stores use base + offset: as constants GCC
 * would hold every address in a register of its own and spill them to the stack. */
static inline volatile uint32_t *cmd_block(void)
{
    volatile uint32_t *cmd = (volatile uint32_t *)CMD_BASE;
    __asm__("" : "+r"(cmd));
    return cmd;
}

/* DMA commands. The router holds the high address halves and the write route, so they are
 * written once (dma_init); a read writes its route only when it changes (rd_route). */
/* The VPU's five writes. The four address registers are sticky, so a run of instructions over
 * the same region costs one write of each; vpu_i is the commit. */
static inline void vpu_mask(volatile uint32_t *cmd, uint32_t lane_last)
{
    cmd[VPU_LANE_MASK] = lane_last;
}

static inline void vpu_rw0(volatile uint32_t *cmd, uint32_t r0_base, uint32_t w0_base)
{
    cmd[VPU_VRF_RW0] = VRF_RW0_WORD(r0_base, w0_base);
}

static inline void vpu_r1(volatile uint32_t *cmd, uint32_t r1_base)
{
    cmd[VPU_VRF_R1] = r1_base;
}

static inline void vpu_aux(volatile uint32_t *cmd, uint32_t param)
{
    cmd[VPU_AUX_PARAM] = param;
}

static inline void vpu_i(volatile uint32_t *cmd, uint32_t inst)
{
    cmd[VPU_INST] = inst;
}

/* A frame commit for StateBuf: the one write in this block no lane consumes. */
static inline void vpu_gdn_state(volatile uint32_t *cmd, uint32_t heads, uint32_t lane_last)
{
    cmd[VPU_GDN_STATE] = GDN_STATE_WORD(heads, lane_last);
}

/* Keep byte addresses intact through every schedule. Small images use the same RV32
 * inner loops as before. A larger image also tracks both high address registers. Its
 * first request, and the first request in each new 4 GiB window, use the same helpers. */
#ifdef DMA_IMAGE_END
_Static_assert(DMA_IMAGE_END <= (1ull << 40), "image exceeds the DMA address width");
typedef __typeof__(__builtin_choose_expr(DMA_IMAGE_END > (1ull << 32),
                                         (uint64_t)0, (uint32_t)0)) dma_addr_t;
#else
typedef uint32_t dma_addr_t;
#endif

__attribute__((unused)) static uint32_t dma_rd_hi_cur, dma_wr_hi_cur;

static inline void dma_init64(volatile uint32_t *cmd)
{
    dma_rd_hi_cur = 0u;
    dma_wr_hi_cur = 0u;
    cmd[RD_ADDR_HI] = 0u;
    cmd[WR_ADDR_HI] = 0u;
    cmd[WR_ROUTE] = WR_SRC_ACT;
}

static inline void rd64(volatile uint32_t *cmd, uint64_t addr, uint32_t len)
{
    uint32_t hi = (uint32_t)(addr >> 32);
    if (hi != dma_rd_hi_cur) {
        cmd[RD_ADDR_HI] = hi;
        dma_rd_hi_cur = hi;
    }
    cmd[RD_ADDR_LO] = (uint32_t)addr;
    cmd[RD_LEN] = len;
}

static inline void wr64(volatile uint32_t *cmd, uint64_t addr, uint32_t len)
{
    uint32_t hi = (uint32_t)(addr >> 32);
    if (hi != dma_wr_hi_cur) {
        cmd[WR_ADDR_HI] = hi;
        dma_wr_hi_cur = hi;
    }
    cmd[WR_ADDR_LO] = (uint32_t)addr;
    cmd[WR_LEN] = len;
}

static inline void dma_init(volatile uint32_t *cmd)
{
    dma_init64(cmd);
}

static inline void rd_route(volatile uint32_t *cmd, uint32_t route)
{
    cmd[RD_ROUTE] = route;
}

static inline void rd(volatile uint32_t *cmd, dma_addr_t addr, uint32_t len)
{
    if (sizeof(addr) > 4u) {
        rd64(cmd, addr, len);
    } else {
        cmd[RD_ADDR_LO] = (uint32_t)addr;
        cmd[RD_LEN] = len;
    }
}

static inline void wr(volatile uint32_t *cmd, dma_addr_t addr, uint32_t len)
{
    if (sizeof(addr) > 4u) {
        wr64(cmd, addr, len);
    } else {
        cmd[WR_ADDR_LO] = (uint32_t)addr;
        cmd[WR_LEN] = len;
    }
}

static inline volatile uint32_t *host_block(void)
{
    volatile uint32_t *h = (volatile uint32_t *)HOST_BASE;
    __asm__("" : "+r"(h));
    return h;
}

static inline void wait_run(void)
{
    while ((((volatile uint32_t *)HOST_BASE)[HOST_STATUS] & 1u) == 0u) {
    }
}

static inline void report_done(uint32_t code)
{
    ((volatile uint32_t *)HOST_BASE)[HOST_DONE] = code;
}

#endif

/* ---- MoE (doc/interface/registers.md §8), added for cases/system/moe ---------------------------------- */
#ifndef ACCEL_MOE_H
#define ACCEL_MOE_H

/* Command offset (word from CMD_BASE): moe_cfg* [9:0] token count T starts a workload. */
#define MOE_CFG 0x90u
/* Read only: status ([0] READY, [1] error) and the batch count, words from MOE_BASE; the table
 * word i at MOE_TABLE + 4i: per batch a header {count[31:16], expert[15:0]}, then ceil(count / 2)
 * words of two token ids (the first in the low half). */
#define MOE_BASE 0xf0000000u
#define MOE_STATUS 0u
#define MOE_COUNT 1u
#define MOE_TABLE 0xf0010000u
#define MOE_READY 1u
#define MOE_ERROR 2u

/* Wait for the published table; returns the batch count. */
static inline uint32_t moe_wait(void)
{
    volatile uint32_t *moe = (volatile uint32_t *)MOE_BASE;
    while ((moe[MOE_STATUS] & MOE_READY) == 0u) {
    }
    return moe[MOE_COUNT];
}

/* The batch count as it stands, which is not the same question as moe_wait's. moe_mapping walks
 * the experts in ascending order and cuts each one's list into batches; it writes a batch's token
 * ids first and its header last, and increments this count in the same clk as that header write.
 * So count == k means batches 0 .. k-1 are whole in the table, and a caller may issue batch i as
 * soon as the count passes i -- it does not have to wait for the mapping to finish. The first
 * expert is typically published a long way before the last: the walk is three clks an expert over
 * every expert in the model, while the first selected one is near the front of that range.
 *
 * Read READY before the count, never after. READY rises in the same clk as the final increment, so
 * a count read that follows a READY of 1 is the final count; the other order can see a stale count
 * with READY already set and drop the last batch. */
static inline uint32_t moe_count(void)
{
    return ((volatile uint32_t *)MOE_BASE)[MOE_COUNT];
}

static inline uint32_t moe_status(void)
{
    return ((volatile uint32_t *)MOE_BASE)[MOE_STATUS];
}

/* done's error code after a MoE: 1 when moe_mapping reported an error. */
static inline uint32_t moe_error(void)
{
    return (moe_status() & MOE_ERROR) != 0u;
}

static inline uint32_t moe_word(uint32_t i)
{
    return ((volatile uint32_t *)MOE_TABLE)[i];
}

/* ---- GDN mixer (cases/system/gdn): the StateBuf write source and ActBuf ONE (VW1 / ST,
 * lane_last only). gdn_commit moved into the VPU block above as vpu_gdn_state; VpuBuf's write
 * stream 1 and stride 2 went with VpuBuf, and ActBuf's VR no longer has a flow bypass or a tag
 * (act_cmd[24:19] is reserved and reads 0) -- every ActBuf read to the VPU is vpu_read now. ---- */
#define WR_SRC_STATE 1u
#define ACT_ONE 2u

#endif
