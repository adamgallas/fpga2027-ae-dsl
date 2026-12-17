// Optional CPython hot paths for K64 x 4-column WPACK beats.
// Transfer order and feedback are deliberately identical to numeric.gemm.
// Inputs are immutable Python tuples of 18-bit slots and the DMA byte string.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>

namespace vpu {
PyObject *mul_e6m11(PyObject *, PyObject *);
PyObject *vec(PyObject *, PyObject *);
PyObject *quant(PyObject *, PyObject *);
PyObject *maximum(PyObject *, PyObject *);
}

namespace {
using std::int16_t;
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;

inline int bit_length(uint32_t n) {
    return n ? 32 - __builtin_clz(n) : 0;
}

inline uint32_t jam(uint32_t n, int shift) {
    if (shift <= 0) return n << (-shift);
    return (n >> shift) | ((n & ((1u << shift) - 1)) != 0);
}

struct Accumulator {
    uint32_t feedback = 0;
    uint16_t port = 0;
};

// numeric.gemm.postscale.term and accumulate, including the one's-complement
// magnitude of a negative array sum. The low bit of the feedback is sticky.
inline void postscale(Accumulator &out, int fixed, int ws, int xs) {
    const int negative = fixed < 0;
    const uint32_t mag = negative ? ~fixed : fixed;
    const int lead = std::max(0, bit_length(mag) - 1);
    const int we = (ws >> 9) & 63, xe = (xs >> 9) & 63;
    const uint32_t first = jam(mag, lead - 9) * (512 | (xs & 511));
    const int carry = first >> 19;
    const uint32_t second = jam(first, 9 + carry) * (512 | (ws & 511));
    const int te = lead + xe + carry + we - 31 + int(second >> 19);
    const uint32_t ts = jam(second, 5 + (second >> 19));
    const bool zero = !mag || !we || !xe;
    const int ae = (out.feedback >> 11) & 63;
    const uint32_t af = 2048 | (out.feedback & 2047);
    const int old_sign = out.feedback >> 17;
    const uint32_t a = ae ? af << 1 : 0;
    const uint32_t b = zero ? 0 : (ts >> 1) | (ts & 1);
    const bool wins = !ae || (!zero && (te > ae || (te == ae && ts > (af << 2))));
    const uint32_t big = wins ? b : a;
    const uint32_t small = jam(wins ? a : b, std::min(15, std::abs(te - ae)));
    const uint32_t total = negative != old_sign ? big - small : big + small;
    const int sign = wins ? negative : old_sign;
    const int shift = 14 - bit_length(total);
    const int exp = (wins ? te : ae) + 1 - shift;
    if (!total || exp <= 0) {
        out = {};
        return;
    }
    // The 13-bit aligned magnitudes bound the sum to 14 bits.
    const uint32_t norm = total << shift;
    out.feedback = (sign << 17) | (std::min(63, exp) << 11)
                   | ((norm >> 2) & 2046) | bool(norm & 7);
    const uint32_t magnitude = (exp << 9) | ((norm >> 4) & 511);
    const uint32_t rounded = magnitude + (bool(norm & 8) && bool(norm & 23));
    out.port = (sign << 15) | std::min(0x7e00u, rounded);
}

// Decode two signed nibbles per byte. The two independent reductions are
// amenable to ordinary compiler vectorization without ISA-specific flags.
inline void pair(const uint8_t *data, const uint8_t *headers, const int16_t *x,
                 uint16_t xs, Accumulator *dst) {
    int even = 0, odd = 0;
    for (int i = 0; i < 64; ++i) {
        const int v = data[i];
        even += x[i] * (((v & 15) ^ 8) - 8);
        odd += x[i] * (((v >> 4) ^ 8) - 8);
    }
    postscale(dst[0], even, headers[0] | (headers[1] << 8), xs);
    postscale(dst[1], odd, headers[2] | (headers[3] << 8), xs);
}

void project(const uint8_t *src, int m, int k, int padded_n, int pack,
             const int16_t *x, const uint16_t *xs, Accumulator *out) {
    const int groups = k / 64;
    int beat = 0;
    for (int r = 0; r < groups; ++r) {
        for (int j = 0; j < padded_n; j += 4) {
            const auto *headers = src + 8 * beat;
            const auto *data = src + 128 * (beat + 1);
            for (int lane = 0; lane < m; ++lane) {
                const auto *codes = x + lane * k + 64 * r;
                const auto scale = xs[lane * groups + r];
                auto *dst = out + lane * padded_n + j;
                pair(data, headers, codes, scale, dst);
                pair(data + 64, headers + 4, codes, scale, dst + 2);
            }
            if (++beat == pack) {
                beat = 0;
                src += 128 * (pack + 1);
            }
        }
    }
}

PyObject *invalid(const char *reason) {
    PyErr_SetString(PyExc_ValueError, reason);
    return nullptr;
}

bool row_of(PyObject *x, int n) {
    return PyTuple_Check(x) && PyTuple_GET_SIZE(x) == n;
}

PyObject *dot(PyObject *, PyObject *args) {
    PyObject *raw, *rows, *scales;
    int n, pack;
    if (!PyArg_ParseTuple(args, "SiiO!O!:dot", &raw, &n, &pack,
                          &PyTuple_Type, &rows, &PyTuple_Type, &scales)) return nullptr;
    const auto lanes = PyTuple_GET_SIZE(rows);
    if (lanes < 1 || lanes > 4 || !row_of(scales, int(lanes)))
        return invalid("W4 requires one to four matching activation and scale rows");
    if (n < 1 || n > 2048 || pack < 1 || pack > 16 || (pack & (pack - 1)))
        return invalid("invalid W4 width or pack size");
    PyObject *first = PyTuple_GET_ITEM(rows, 0);
    if (!PyTuple_Check(first) || PyTuple_GET_SIZE(first) > (1 << 13))
        return invalid("invalid W4 activation row");
    const int m = int(lanes), k = int(PyTuple_GET_SIZE(first)), groups = k / 64;
    const int padded_n = (n + 3) & ~3;
    const int beats = groups * (padded_n / 4);
    if (k < 64 || k % 64 || beats % pack || PyBytes_GET_SIZE(raw) != (beats + beats / pack) * 128)
        return invalid("incomplete W4 image or K group");
    std::vector<int16_t> x;
    std::vector<uint16_t> xs;
    std::vector<Accumulator> out;
    try {
        x.resize(m * k);
        xs.resize(m * groups);
        out.resize(m * padded_n);
    } catch (const std::bad_alloc &) {
        return PyErr_NoMemory();
    }
    for (int lane = 0; lane < m; ++lane) {
        auto *row = PyTuple_GET_ITEM(rows, lane);
        auto *scale = PyTuple_GET_ITEM(scales, lane);
        if (!row_of(row, k) || !row_of(scale, groups))
            return invalid("W4 operand rows disagree on K");
        for (int i = 0; i < k; ++i) {
            const long word = PyLong_AsLong(PyTuple_GET_ITEM(row, i));
            if (word == -1 && PyErr_Occurred()) return nullptr;
            if (word < 0 || word > 0x3ffff) return invalid("expected raw ACT slots");
            const int code = int(word ^ 0x20000) - 0x20000;
            if (std::abs(code) > 16383) return invalid("the packed INT4 DOT requires |activation| <= 16383");
            x[lane * k + i] = int16_t(code);
        }
        for (int r = 0; r < groups; ++r) {
            const long word = PyLong_AsLong(PyTuple_GET_ITEM(scale, r));
            if (word == -1 && PyErr_Occurred()) return nullptr;
            if (word < 0 || word > 65535) return invalid("invalid E6M9 scale");
            xs[lane * groups + r] = uint16_t(word);
        }
    }
    const auto *data = reinterpret_cast<const uint8_t *>(PyBytes_AS_STRING(raw));
    Py_BEGIN_ALLOW_THREADS
    project(data, m, k, padded_n, pack, x.data(), xs.data(), out.data());
    Py_END_ALLOW_THREADS
    PyObject *result = PyTuple_New(m);
    if (!result) return nullptr;
    for (int lane = 0; lane < m; ++lane) {
        PyObject *row = PyTuple_New(n);
        if (!row) {
            Py_DECREF(result);
            return nullptr;
        }
        PyTuple_SET_ITEM(result, lane, row);
        for (int j = 0; j < n; ++j) {
            PyObject *word = PyLong_FromLong(out[lane * padded_n + j].port);
            if (!word) {
                Py_DECREF(result);
                return nullptr;
            }
            PyTuple_SET_ITEM(row, j, word);
        }
    }
    return result;
}

PyMethodDef methods[] = {
    {"dot", dot, METH_VARARGS, "Packed W4 x QACT projection, returning raw E6M9 rows."},
    {"vec", vpu::vec, METH_VARARGS, "Execute one VEC row with its reduction and fault taps."},
    {"quant", vpu::quant, METH_VARARGS, "Quantize a row of E6M11 words and its AMAX stream."},
    {"maximum", vpu::maximum, METH_VARARGS, "Select a stable TOPK or ARGMAX chunk from raw E6M11."},
    {"mul_e6m11", vpu::mul_e6m11, METH_VARARGS, "Checked VEC MUL, returning (E6M11 word, fault)."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_dataflow_dsl_w4", nullptr, -1, methods,
    nullptr, nullptr, nullptr, nullptr
};
}  // namespace

PyMODINIT_FUNC PyInit__dataflow_dsl_w4() {
    return PyModule_Create(&module);
}
