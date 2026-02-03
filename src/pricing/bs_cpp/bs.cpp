/**
 * Black-Scholes European call price (C++ hot path).
 * Reference: Hull, Options, Futures, and Other Derivatives.
 * Bind with pybind11: see README in this directory.
 */
#include <cmath>
#include <pybind11/pybind11.h>

namespace py = pybind11;

double norm_cdf(double x) {
    return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
}

double black_scholes_call_cpp(double S, double K, double T, double r, double sigma) {
    if (T <= 0 || sigma <= 0) return 0.0;
    double d1 = (std::log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * std::sqrt(T));
    double d2 = d1 - sigma * std::sqrt(T);
    return S * norm_cdf(d1) - K * std::exp(-r * T) * norm_cdf(d2);
}

PYBIND11_MODULE(bs_cpp, m) {
    m.def("black_scholes_call_cpp", &black_scholes_call_cpp,
          py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("sigma"));
}
