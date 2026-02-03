cmake_minimum_required(VERSION 3.4)
project(bs_cpp)
find_package(pybind11 REQUIRED)
pybind11_add_module(bs_cpp bs.cpp)
