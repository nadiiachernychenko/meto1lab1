#include <iostream>
#include <string>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <limits>

static inline double f(double x) { return x * x * x - 7.0 * x - 6.0; }
static inline double fp(double x) { return 3.0 * x * x - 7.0; }
static inline double fpp(double x) { return 6.0 * x; }

static std::string comma_to_dot(std::string s) { for (char& c : s) if (c == ',') c = '.'; return s; }

static double read_double(const char* prompt, double defv) {
    while (true) {
        char buf[256];
        std::printf("%s [%.10f]: ", prompt, defv);
        std::fflush(stdout);
        if (!std::cin.getline(buf, sizeof(buf))) {
            std::cin.clear();
            std::puts("Input error. Using default value.");
            return defv;
        }
        std::string line(buf);
        if (line.empty()) return defv;
        try { return std::stod(comma_to_dot(line)); }
        catch (...) { std::puts("Error: enter a numeric value (e.g. 3.5 or 2,5). Try again."); }
    }
}

static double read_eps(const char* prompt, double defv, double EPS_MIN, double EPS_MAX) {
    while (true) {
        double v = read_double(prompt, defv);
        if (v < EPS_MIN || v > EPS_MAX) {
            std::printf("Epsilon must be in [%.0e, %.0e]. Try again.\n", EPS_MIN, EPS_MAX);
            continue;
        }
        return v;
    }
}

int main() {
    std::puts("Modified Newton for f(x)=x^3 - 7x - 6");
    std::puts("Choose one root interval:");
    std::puts("  near -2:  a=-2.5, b=-1.6");
    std::puts("  near -1:  a=-1.3, b=-0.6");
    std::puts("  near  3:  a= 2.5, b= 3.5");

    const double EPS_MIN = 1e-8, EPS_MAX = 1e-1;
    double eps = read_eps("eps (tolerance)", 1e-3, EPS_MIN, EPS_MAX);

    double a = 2.5, b = 3.5;
    while (true) {
        a = read_double("a", a);
        b = read_double("b", b);
        if (a > b) std::swap(a, b);

        if (!(b > a)) { std::puts("Error: need a < b. Try again."); continue; }

        double fa = f(a), fb = f(b);
        if (fa * fb >= 0) {
            std::printf("f(a)*f(b) = %.6f >= 0. Choose [a,b] with f(a)*f(b) < 0.\n", fa * fb);
            continue;
        }

        if (a * b <= 0) { std::puts("f''(x)=6x changes sign on [a,b]. Interval must not cross 0."); continue; }

        double fpa = fp(a), fpb = fp(b);
        if (fpa * fpb <= 0) { std::puts("f'(x) changes sign on [a,b]. Choose interval with sign-constant f'."); continue; }
        break;
    }

    auto contraction_q = [&](double x0)->double {
        double fp0 = fp(x0);
        auto q_at = [&](double x) { return std::fabs(1.0 - fp(x) / fp0); };
        return std::max(q_at(a), q_at(b));
        };

    double x0 = 0.5 * (a + b);
    while (true) {
        x0 = read_double("x0 (initial guess)", x0);
        if (!(a <= x0 && x0 <= b)) { std::printf("x0=%.10f must be inside [a,b]=[%.10f, %.10f].\n", x0, a, b); continue; }
        double fp0 = fp(x0);
        if (fp0 == 0.0) { std::puts("f'(x0)=0. Choose different x0."); continue; }
        double q = contraction_q(x0);
        if (q >= 1.0) { std::printf("q=%.6f >= 1. No contraction for this x0. Choose another x0.\n", q); continue; }
        break;
    }

    double fp0 = fp(x0);
    auto g = [&](double x) { return x - f(x) / fp0; };
    auto q_at = [&](double x) { return std::fabs(1.0 - fp(x) / fp0); };
    double q = std::max(q_at(a), q_at(b));

    double x1 = g(x0);
    long long n_ap = -1;
    double denom = std::fabs(x1 - x0), rhs = eps * (1.0 - q);
    if (denom > 0.0 && rhs > 0.0) {
        double val = std::log(rhs / denom) / std::log(q);
        n_ap = (long long)std::ceil(val);
        if (n_ap < 0) n_ap = 0;
    }

    std::printf("\nA priori estimate (Modified Newton): q=%.10f, n >= %lld\n", q, n_ap);

    double fpa = fp(a), fpb = fp(b);
    double m1 = std::min(std::fabs(fpa), std::fabs(fpb));
    double M2 = std::max(std::fabs(fpp(a)), std::fabs(fpp(b)));
    double dist0 = std::max(std::fabs(x0 - a), std::fabs(x0 - b));
    double q_newton_est = (m1 > 0.0) ? (M2 * dist0) / (2.0 * m1)
        : std::numeric_limits<double>::infinity();
    std::printf("Classic Newton (comparison): m1=%.6f, M2=%.6f, est. q_N <= %.6f\n", m1, M2, q_newton_est);

    std::puts("\n       k                 x_k               f(x_k)            |dx|");
    int k = 0;
    double x_prev = x0;
    std::printf("%8d %20.10f %20.10f %16.10f\n", k, x_prev, f(x_prev), 0.0);

    const int MAX_IT = 100000;
    bool converged = false;
    for (k = 1; k <= MAX_IT; ++k) {
        double x_next = g(x_prev);
        double dx = std::fabs(x_next - x_prev);
        std::printf("%8d %20.10f %20.10f %16.10f\n", k, x_next, f(x_next), dx);
        if (dx <= eps) { x_prev = x_next; converged = true; break; }
        x_prev = x_next;
    }

    if (converged) {
        std::printf("\nConvergence condition |dx| <= eps satisfied.\n");
        std::printf("Result: x* = %.10f\nf(x*) = %.10f\neps = %.10f\nIterations (a posteriori) = %d\n",
            x_prev, f(x_prev), eps, k);
    }
    else {
        std::fprintf(stderr, "\nNot converged in %d iterations. Try different [a,b], x0, or eps.\n", MAX_IT);
    }
    return 0;
}
