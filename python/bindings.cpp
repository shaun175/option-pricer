#include "pricer.hpp"
#include "../cpp/src/simd.hpp"

#include <pybind11/pybind11.h>

#include <chrono>
#include <string>

namespace py = pybind11;
using namespace pybind11::literals;
using namespace std::chrono_literals;

namespace {

pricer::Payoff read_payoff(const std::string& name) {
    if (name == "arithmetic") return pricer::Payoff::Arithmetic;
    if (name == "european") return pricer::Payoff::European;
    if (name == "geometric") return pricer::Payoff::Geometric;
    throw std::invalid_argument("payoff must be european, geometric or arithmetic");
}

py::dict simulate(pricer::Option option, const std::string& method, const std::string& payoff,
                  std::int64_t paths, std::int64_t seed, std::int64_t pilot, std::int64_t threads) {
    const auto kind = read_payoff(payoff);
    using Clock = std::chrono::steady_clock;
    auto next_check = Clock::now() + 100ms;
    const char* warning = nullptr;
    py::object signal_error;
    const pricer::SimulationHooks hooks{
        .warning = [&](const char* message) { warning = message; },
        .stop_requested = [&] {
            if (Clock::now() < next_check)
                return false;
            py::gil_scoped_acquire acquire;
            // Save KeyboardInterrupt (or a custom signal handler's exception) here.
            // Only a boolean crosses into the simulation.
            if (PyErr_CheckSignals() < 0) {
                signal_error = py::reinterpret_steal<py::object>(PyErr_GetRaisedException());
                return true;
            }
            next_check = Clock::now() + 100ms;
            return false;
        }
    };

    pricer::ControlVariateResult run{};
    try {
        py::gil_scoped_release release;
        if (method == "plain")
            run.result = pricer::simulate(option, paths, seed, kind, hooks);
        else if (method == "control")
            run = pricer::simulate_control_variate(option, paths, seed, kind, pilot, hooks);
        else if (method == "threaded")
            run = pricer::simulate_control_variate_threaded(option, paths, seed, threads, kind, pilot, hooks);
        else if (method == "simd")
            run = pricer::simulate_control_variate_simd(option, paths, seed, threads, kind, pilot, hooks);
        else
            throw std::invalid_argument("method must be plain, control, threaded or simd");
    } catch (const pricer::SimulationStopped&) {
        PyErr_SetRaisedException(signal_error.release().ptr());
        throw py::error_already_set();
    }

    // Skip the public Python wrapper when pointing to the user's call.
    if (warning && PyErr_WarnEx(PyExc_RuntimeWarning, warning, 2) < 0)
        throw py::error_already_set();

    const auto& r = run.result;
    py::dict result("price"_a=r.price, "standard_error"_a=r.standard_error,
                    "half_width"_a=r.half_width, "paths"_a=r.paths);
    if (method != "plain") {
        result["pilot_paths"] = run.pilot_paths;
        result["b"] = run.b;
    }
    return result;
}

} // namespace

PYBIND11_MODULE(_core, m) {
    py::class_<pricer::Option>(m, "Option")
        .def(py::init<double, double, double, double, double, std::int64_t>())
        .def("validate", &pricer::Option::validate);
    m.def("european_call", &pricer::european_call);
    m.def("geometric_call", &pricer::geometric_call);
    m.def("simulate", &simulate);
    m.def("require_simd", &pricer::detail::require_simd);
    m.attr("default_pilot_paths") = pricer::default_pilot_paths;
}
