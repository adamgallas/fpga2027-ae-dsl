// One CPython call per lane row. No floating point or fused MUL+ADD.
// See numeric/e6 and numeric/vpu for the standalone reference.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace vpu {
namespace {
using std::uint8_t;
using std::uint32_t;

constexpr int sign = 0x20000;
constexpr int largest = (63 << 11) - 1;
constexpr int capacity = 2048;

// ir.vpu.Template, AccMode and numeric.vpu.Fault in wire order.
enum Template {
    ADD_Q, ADD_C, SUB_C, PASS, MUL_C, MUL_Q, NORM, MUL_ADD,
    ROPE, SFU_SIG, SFU_DECAY, SILU, SILU_L2, SOFTPLUS_MUL, UG, COPY_C
};
enum Mode { MEAN, SUM_EPS, SCALE_N, SUM };
enum Fault { ADD = 1, MUL = 2, SFU = 4, ACC = 8, RR = 16 };

PyObject *invalid(const char *reason) {
    PyErr_SetString(PyExc_ValueError, reason);
    return nullptr;
}

// Match numeric.e6.formats.require_word, including bool and oversized integers.
bool e6_word(PyObject *obj, int &word) {
    if (PyBool_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "expected an integer E6 word");
        return false;
    }
    int overflow;
    long value = PyLong_AsLongAndOverflow(obj, &overflow);
    if (value == -1 && PyErr_Occurred()) return false;
    if (overflow || value < 0 || value > 0x3ffff) {
        invalid("expected an unsigned 18-bit word");
        return false;
    }
    word = int(value);
    return true;
}

bool read_row(PyObject *row, int *dst, int n) {
    if (!PyTuple_Check(row) || PyTuple_GET_SIZE(row) != n) {
        invalid("VPU operand row length mismatch");
        return false;
    }
    for (int i = 0; i < n; ++i)
        if (!e6_word(PyTuple_GET_ITEM(row, i), dst[i])) return false;
    return true;
}

PyObject *write_row(const int *src, int n) {
    auto *out = PyTuple_New(n);
    if (!out) return nullptr;
    for (int i = 0; i < n; ++i) {
        auto *word = PyLong_FromLong(src[i]);
        if (!word) {
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(out, i, word);
    }
    return out;
}

inline int exponent(int word) { return (word >> 11) & 63; }
inline int significand(int word) { return 2048 | (word & 2047); }
inline int leading(uint32_t value) { return 31 - __builtin_clz(value); }

// All shifts left here normalize to a 12-bit significand.
inline int rounded(uint32_t value, int shift) {
    if (shift <= 0) return value << -shift;
    if (shift > 31) return 0;
    return (value + (1u << (shift - 1)) - 1 + ((value >> shift) & 1)) >> shift;
}

// ADD and MUL flush before rounding. ACC checks both limits afterwards.
inline int pack(int polarity, uint32_t value, int unit, int &faults, Fault op) {
    if (!value) return polarity;
    const int lead = leading(value);
    int field = lead + unit + 31;
    if (op != ACC && field <= 0) return polarity;
    const int kept = rounded(value, lead - 11);
    field += kept >> 12;
    if (field <= 0 || field > 62) {
        faults |= op;
        return polarity | (field > 62 ? largest : 0);
    }
    return polarity | (field << 11) | (kept & 2047);
}

int add(int a, int b, int &faults) {
    const int ea = exponent(a), eb = exponent(b);
    if (ea == 63 || eb == 63) faults |= ADD;
    const int top = std::max(ea, eb);
    // Retain both significands exactly through a gap of 13. A smaller
    // operand beyond this window is below 1/2 ULP even just below a power of 2.
    auto align = [top](int word, int exp) {
        if (!exp || top - exp > 13) return 0;
        const int mag = significand(word) << (13 - (top - exp));
        return word & sign ? -mag : mag;
    };
    const int sum = align(a, ea) + align(b, eb);
    if (!sum) return a & b & sign;
    return pack(sum < 0 ? sign : 0, std::abs(sum), top - 31 - 11 - 13, faults, ADD);
}

int mul(int a, int b, int &faults) {
    const int ea = exponent(a), eb = exponent(b);
    if (ea == 63 || eb == 63) faults |= MUL;
    const int product = ea && eb ? significand(a) * significand(b) : 0;
    return pack((a ^ b) & sign, product, ea + eb - 62 - 22, faults, MUL);
}

enum Curve { SIGMOID, SOFTPLUS, DECAY };
int sfu(int word, Curve curve, const uint8_t *rom, int &faults) {
    const int e = exponent(word);
    if (e == 63) faults |= SFU;
    const int pos = e < 19 ? 4 : (significand(word) << 7) >> std::max(0, 34 - e);
    constexpr int prefix[] = {0, 0x800, 0xc00, 0xe00};
    constexpr int shift[] = {5, 6, 8, 15};
    constexpr int mask[] = {0x7ff, 0x3ff, 0x1ff, 7};
    const int region = std::clamp(e - 31, 0, 3);
    const int cell = prefix[region] | ((pos >> shift[region]) & mask[region]) | (e > 34 ? 7 : 0);
    auto lookup = [rom, curve](int offset) {
        const uint8_t *p = rom + 2 * (4096 * curve + offset);
        return p[0] | ((p[1] & 1) << 8);
    };
    const int value = (lookup(0xf00 + (cell >> 4)) << 6) + lookup(cell);
    int acc;
    if (word & sign) acc = value << 5;
    else if (curve == SOFTPLUS) acc = pos + value;
    else if (curve == DECAY) acc = 1 << 15;
    else acc = (1 << 15) - value;
    if (acc <= 0) return 0;
    const int lead = leading(acc);
    int field = lead + 31 - (word & sign ? 20 : 15);
    if (curve == SOFTPLUS && e > 34 && !(word & sign)) field = e;
    // Half up at the SFU only. Keep the carry into the next exponent.
    const int norm = lead < 12 ? acc << (12 - lead) : acc >> (lead - 12);
    return (((field << 11) | ((norm >> 1) & 2047)) + (norm & 1)) & (sign - 1);
}

// Both RR uses below have nonnegative operands (ACC and QUANT AMAX).
int rr(int word, bool rsqrt, const uint8_t *rom, int &faults) {
    const int e = exponent(word);
    const int frac = word & 2047;
    if (!e || e == 63) faults |= RR;
    if (!e) return largest;
    const bool exact = !frac && (!rsqrt || (e & 1));
    const int field = (rsqrt ? (92 - e) / 2 : 61 - e) + exact;
    if (field <= 0) return 0;
    if (exact) return field << 11;
    const int bank = rsqrt ? 2 + (e & 1) : 0;
    const int cell = frac >> 1;
    const int fine = rom[(bank << 10) | cell];
    const int coarse = rom[0x400 | (bank << 6) | (cell >> 4)];
    return (field << 11) | ((coarse << 4) + fine);
}

// Default guard width 6, EPS=2^-20. CmdExec presents one term every cycle.
// Explicit bubble schedules use numeric.e6.acc in the lane executor.
int accumulate(const int *terms, int n, int mode, int &faults) {
    struct Term { int value, rebase, anchor; };
    constexpr int term_width = 23;
    int anchor = -16, sum_anchor = -16;
    Term pending[2] = {};
    uint32_t sum = 0;
    const int offset = mode == MEAN ? -leading(n) : mode == SCALE_N ? leading(n) : 0;
    const int beats = n + (mode != SUM);
    for (int i = 0; i < beats + 2; ++i) {
        Term next{};
        if (i < beats) {
            const int word = i < n ? terms[i] : 11 << 11;
            const int top = exponent(word) - 31 - (i == n ? std::min(offset, 0) : 0);
            // Plan with pre-edge feedback, including the delayed anchor.
            const bool crowded = sum >= 1 << term_width && sum_anchor == anchor;
            int target = anchor + (i >= 3 && crowded);
            if (exponent(word)) {
                // ceil(top / 4), also for negative exponents.
                target = std::max(target, (top + 32 + 3) / 4 - 8);
                next.value = rounded(significand(word) << (term_width - 12), 4 * target - top);
            }
            const int delta = target - anchor;
            next.rebase = delta >= 4 ? term_width + 3 : 4 * delta;
            next.anchor = anchor = target;
        }
        Term &old = pending[i % 2];
        if (i >= 2) {
            sum = (sum >> old.rebase) + old.value;
            sum_anchor = old.anchor;
        }
        old = next;
    }
    return pack(0, sum, 4 * sum_anchor + offset - (term_width - 1), faults, ACC);
}
} // namespace

PyObject *mul_e6m11(PyObject *, PyObject *args) {
    PyObject *x, *y;
    if (!PyArg_UnpackTuple(args, "mul_e6m11", 2, 2, &x, &y)) return nullptr;
    int a, b, faults = 0;
    if (!e6_word(x, a) || !e6_word(y, b)) return nullptr;
    const int word = mul(a, b, faults);
    return Py_BuildValue("(iO)", word, faults ? Py_True : Py_False);
}

PyObject *vec(PyObject *, PyObject *args) {
    int op, mode, amax;
    PyObject *p, *q, *c, *sfu_table, *rr_table;
    if (!PyArg_ParseTuple(args, "iipOOOSS:vec", &op, &mode, &amax, &p, &q, &c,
                          &sfu_table, &rr_table)) return nullptr;
    if (op < ADD_Q || op > COPY_C || mode < MEAN || mode > SUM)
        return invalid("invalid VEC template or accumulator mode");
    if (PyBytes_GET_SIZE(sfu_table) != 24576 || PyBytes_GET_SIZE(rr_table) != 4096)
        return invalid("incorrect VPU ROM length");
    const auto *sfu_rom = reinterpret_cast<const uint8_t *>(PyBytes_AS_STRING(sfu_table));
    const auto *rr_rom = reinterpret_cast<const uint8_t *>(PyBytes_AS_STRING(rr_table));
    PyObject *row = op == COPY_C ? c : p;
    if (!PyTuple_Check(row) || !PyTuple_GET_SIZE(row) || PyTuple_GET_SIZE(row) > capacity)
        return invalid("expected 1..2048 VEC operands");
    const int n = int(PyTuple_GET_SIZE(row));
    const bool use_q = op == ADD_Q || op == MUL_Q || op == MUL_ADD;
    const bool use_c = op == ADD_C || op == SUB_C || op == MUL_C || op == NORM
                       || op == MUL_ADD || op == ROPE || op == SOFTPLUS_MUL || op == COPY_C;
    const bool reduce = op == NORM || op == SFU_DECAY || op == SILU_L2;
    if ((op == ROPE || op == UG) && (n & 1))
        return invalid("a paired VEC needs an even entrance length");
    if (reduce && (mode == MEAN || mode == SCALE_N) && (n & (n - 1)))
        return invalid("MEAN and SCALE_N require a power-of-two row length");
    if ((p != Py_None) != (op != COPY_C) || (q != Py_None) != use_q || (c != Py_None) != use_c)
        return invalid("incorrect VEC port binding");
    if (amax && op != PASS && op != MUL_C && op != MUL_Q && op != NORM && op != ROPE && op != UG)
        return invalid("VEC template has no AMAX tap");

    int x[capacity], y[capacity], coeff[capacity], data[capacity], terms[capacity];
    if (p != Py_None && !read_row(p, x, n)) return nullptr;
    if (use_q && !read_row(q, y, n)) return nullptr;
    if (use_c && !read_row(c, coeff, n)) return nullptr;

    int faults = 0;
    auto silu = [&](int v) { return mul(sfu(v, SIGMOID, sfu_rom, faults), v, faults); };
    // Use the same rounded MUL tap at every edge including the two RoPE
    // products. Operations setting faults are sequenced explicitly.
    for (int i = 0; i < n; ++i) {
        switch (op) {
            case ADD_Q: data[i] = add(x[i], y[i], faults); break;
            case ADD_C: data[i] = add(x[i], coeff[i], faults); break;
            case SUB_C: data[i] = add(x[i], coeff[i] ^ sign, faults); break;
            case PASS: data[i] = add(x[i], 0, faults); break;
            case MUL_C: data[i] = mul(x[i], coeff[i], faults); break;
            case MUL_Q: data[i] = mul(x[i], y[i], faults); break;
            case NORM:
                data[i] = mul(x[i], coeff[i], faults);
                terms[i] = mul(x[i], x[i], faults);
                break;
            case MUL_ADD:
                data[i] = add(mul(x[i], coeff[i], faults), y[i], faults);
                break;
            case ROPE: {
                const int cosine = mul(x[i], coeff[i], faults);
                const int sine = mul(x[i + 1], coeff[i + 1], faults);
                data[i] = add(cosine, sine ^ sign, faults);
                const int other_cosine = mul(x[i + 1], coeff[i], faults);
                const int other_sine = mul(x[i], coeff[i + 1], faults);
                data[i + 1] = add(other_cosine, other_sine, faults);
                ++i;
                break;
            }
            case SFU_SIG: data[i] = sfu(x[i], SIGMOID, sfu_rom, faults); break;
            case SFU_DECAY:
                data[i] = terms[i] = sfu(x[i], DECAY, sfu_rom, faults);
                break;
            case SILU: data[i] = silu(x[i]); break;
            case SILU_L2:
                data[i] = silu(x[i]);
                terms[i] = mul(data[i], data[i], faults);
                break;
            case SOFTPLUS_MUL:
                data[i] = mul(sfu(x[i], SOFTPLUS, sfu_rom, faults), coeff[i], faults);
                break;
            case UG:
                data[i / 2] = mul(x[i + 1], silu(x[i]), faults);
                ++i;
                break;
            case COPY_C: data[i] = add(0, coeff[i], faults); break;
        }
    }

    int total = 0, factor = 0;
    if (reduce) {
        total = accumulate(terms, n, mode, faults);
        factor = rr(total, mode != SUM, rr_rom, faults);
    }
    const int length = op == UG ? n / 2 : n;
    int peaks[capacity / 64] = {};
    if (amax) {
        // PASS observes the input, before the ADD flushes tiny magnitudes.
        const int *tap = op == PASS ? x : data;
        for (int i = 0; i < length; ++i) {
            if (exponent(tap[i]) == 63) return invalid("MAX cannot compare a reserved exponent");
            peaks[i / 64] = std::max(peaks[i / 64], tap[i] & (sign - 1));
        }
    }
    return Py_BuildValue("(NNNNNi)", write_row(data, length), write_row(terms, reduce ? n : 0),
                         reduce ? PyLong_FromLong(total) : Py_NewRef(Py_None),
                         reduce ? PyLong_FromLong(factor) : Py_NewRef(Py_None),
                         write_row(peaks, amax ? (length + 63) / 64 : 0), faults);
}

namespace {
bool magnitude(int &word) {
    if (exponent(word) == 63 || (exponent(word) && (word & sign))) {
        invalid("QUANT factors and maxima must be nonnegative E6M11 magnitudes");
        return false;
    }
    word &= sign - 1;
    return true;
}

int code(int word, int gain, int peak_exp, int shift, int limit) {
    if (!exponent(word) || !exponent(gain)) return 0;
    const int right = 53 + peak_exp - shift - exponent(word) - exponent(gain);
    // The raw product is at least 2^22. Any left shift saturates.
    const int product = significand(word) * significand(gain);
    const int mag = right <= 0 ? limit : std::min(limit, rounded(product, right));
    return ((word & sign) ? -mag : mag) & 0x3ffff;
}
} // namespace

PyObject *quant(PyObject *, PyObject *args) {
    PyObject *words, *maxima, *scalar, *table;
    int shift, step;
    if (!PyArg_ParseTuple(args, "OOOipS:quant", &words, &maxima, &scalar, &shift, &step, &table))
        return nullptr;
    if (PyBytes_GET_SIZE(table) != 4096) return invalid("incorrect RR ROM length");
    const auto *rom = reinterpret_cast<const uint8_t *>(PyBytes_AS_STRING(table));
    if (!PyTuple_Check(words) || !PyTuple_GET_SIZE(words) || PyTuple_GET_SIZE(words) > capacity)
        return invalid("expected 1..2048 QUANT operands");
    const bool dynamic = shift == 7 || shift == 13;
    if (!dynamic && (step || (shift != 17 && shift != 20))) return invalid("invalid QUANT rule");
    const int n = int(PyTuple_GET_SIZE(words));
    const int groups = dynamic ? (n + 63) / 64 : 0;
    int data[capacity], peaks[capacity / 64], headers[capacity / 64], factor;
    if (!e6_word(scalar, factor) || !magnitude(factor)) return nullptr;
    if (!read_row(words, data, n) || !read_row(maxima, peaks, groups)) return nullptr;
    int ignored = 0, gain = factor, peak_exp = 31;
    const int limit = dynamic ? (1 << shift) - 1 : 131071;
    for (int i = 0; i < n; ++i) {
        if (dynamic && i % 64 == 0) {
            int peak = peaks[i / 64];
            if (!magnitude(peak)) return nullptr;
            peak_exp = exponent(peak);
            gain = peak_exp && exponent(factor) ? rr((31 << 11) | (peak & 2047), false, rom, ignored) : 0;
            // Header rounding can carry to exponent 63 *before* STEP.
            const int scale = rounded(mul(peak, factor, ignored), 2) - (step ? shift << 9 : 0);
            headers[i / 64] = scale < 512 ? 0 : std::min(scale, (63 << 9) - 1);
        }
        if (exponent(data[i]) == 63) return invalid("QUANT cannot encode a reserved exponent");
        data[i] = code(data[i], gain, peak_exp, shift, limit);
    }
    return Py_BuildValue("(NN)", write_row(data, n), write_row(headers, groups));
}

PyObject *maximum(PyObject *, PyObject *args) {
    PyObject *words;
    int k;
    if (!PyArg_ParseTuple(args, "O!i:maximum", &PyTuple_Type, &words, &k)) return nullptr;
    const auto n = PyTuple_GET_SIZE(words);
    if ((k != 1 && k != 8) || n < k || n > (k == 1 ? 4096 : 256))
        return invalid("invalid TOPK or ARGMAX row length");
    struct Candidate { int key, word, id; };
    Candidate best[8];
    for (int i = 0; i < n; ++i) {
        int word;
        if (!e6_word(PyTuple_GET_ITEM(words, i), word)) return nullptr;
        if (exponent(word) == 63) return invalid("MAX cannot compare a reserved exponent");
        const int mag = word & (sign - 1);
        const int key = word & sign ? -mag : mag;
        // Strict comparison preserves the first ID even across signed zeros.
        int rank = std::min(k, i);
        while (rank && key > best[rank - 1].key) {
            if (rank < k) best[rank] = best[rank - 1];
            --rank;
        }
        if (rank < k) best[rank] = {key, word, i};
    }
    PyObject *out = PyTuple_New(k);
    if (!out) return nullptr;
    for (int i = 0; i < k; ++i) {
        auto *item = Py_BuildValue("(ii)", best[i].word, best[i].id);
        if (!item) {
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(out, i, item);
    }
    return out;
}
} // namespace vpu
