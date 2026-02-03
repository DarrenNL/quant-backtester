# C++ Black-Scholes extension (optional)

Hot-path Black-Scholes call price in C++ for speed. Build with pybind11 and use from Python when available; otherwise the Python implementation in `black_scholes.py` is used.

## Build (Linux/macOS)

```bash
pip install pybind11
cd src/pricing/bs_cpp
mkdir build && cd build
cmake .. && make
# Copy the resulting .so into src/pricing/ or set PYTHONPATH
```

## Usage from Python

```python
try:
    from src.pricing.bs_cpp import black_scholes_call_cpp
    price = black_scholes_call_cpp(100.0, 100.0, 1.0, 0.05, 0.2)
except ImportError:
    from src.pricing.black_scholes import black_scholes_call as black_scholes_call_cpp
```

The main package uses the pure-Python implementation by default so the repo runs without a C++ toolchain.
