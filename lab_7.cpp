#pragma once
#include <iostream>
#include <vector>
#include <complex>
#include <fstream>
#include <string>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <stdexcept>

using namespace std;
using cd = complex<double>;

const double MIN_VALUE = 1e-10;
const double PI = 3.1415926535897932;

static string WaveletName(WaveletType w)
{
    switch (w)
    {
    case WaveletType::HAAR:           return "Haar";
    case WaveletType::SHANNON:        return "Shannon";
    case WaveletType::DAUBECHIES6:    return "D6";
    default:                          return "Unknown";
    }
}


static void CreateSignalP2(int N, double Amp, double NoiseAmp, int freq2,
    vector<cd>& pure, vector<cd>& noise_component, vector<cd>& full)
{
    pure.assign(N, cd(0.0, 0.0));
    noise_component.assign(N, cd(0.0, 0.0));
    full.assign(N, cd(0.0, 0.0));

    for (int idx = 0; idx < N; ++idx)
    {
        double base_signal = 0.0;
        double noise_signal = 0.0;

        bool active_zone = (idx >= N / 4 && idx <= N / 2) ||
            (idx > 3 * N / 4 && idx <= N);

        if (active_zone)
        {
            base_signal = Amp;
            noise_signal = NoiseAmp * cos(2.0 * PI * freq2 * idx / double(N));
        }
        else
        {
            base_signal = 0.0;
            noise_signal = 0.0;
        }

        pure[idx] = cd(base_signal, 0.0);
        noise_component[idx] = cd(noise_signal, 0.0);
        full[idx] = cd(base_signal + noise_signal, 0.0);
    }
}

static void CreateSignalP6(int N, double Amp, double NoiseAmp, int freq1, int freq2, double phase,
    vector<cd>& pure, vector<cd>& noise_component, vector<cd>& full)
{
    pure.assign(N, cd(0.0, 0.0));
    noise_component.assign(N, cd(0.0, 0.0));
    full.assign(N, cd(0.0, 0.0));

    for (int idx = 0; idx < N; ++idx)
    {
        const double base_signal = Amp * cos(2.0 * PI * freq1 * idx / double(N) + phase);
        const double noise_signal = NoiseAmp * cos(2.0 * PI * freq2 * idx / double(N));

        pure[idx] = cd(base_signal, 0.0);
        noise_component[idx] = cd(noise_signal, 0.0);
        full[idx] = cd(base_signal + noise_signal, 0.0);
    }
}

static void SaveSignalData(const string& filename, const vector<cd>& pure,
    const vector<cd>& noise_component, const vector<cd>& full)
{
    ofstream out(filename);
    out << "index,pure,noise,full\n";
    for (size_t i = 0; i < full.size(); ++i)
        out << i << "," << pure[i].real() << ","
        << noise_component[i].real() << "," << full[i].real() << "\n";
}

static void SaveCoefficients(const string& filename, const vector<cd>& psi_coeffs,
    const vector<cd>& phi_coeffs)
{
    ofstream out(filename);
    out << "k,psi_amplitude,phi_amplitude\n";
    const size_t cnt = min(psi_coeffs.size(), phi_coeffs.size());
    for (size_t k = 0; k < cnt; ++k)
        out << k << "," << abs(psi_coeffs[k]) << "," << abs(phi_coeffs[k]) << "\n";
}

static void SaveReconstructionData(const string& filename, const vector<cd>& original,
    const vector<cd>& low_freq, const vector<cd>& high_freq,
    const vector<cd>& reconstructed)
{
    ofstream out(filename);
    out << "index,original,low_freq,high_freq,reconstructed\n";

    for (size_t i = 0; i < original.size(); ++i)
    {
        out << i << ","
            << original[i].real() << ","
            << low_freq[i].real() << ","
            << high_freq[i].real() << ","
            << reconstructed[i].real() << "\n";
    }
}

static void SaveFilterResult(const string& filename, const vector<cd>& initial,
    const vector<cd>& filtered)
{
    ofstream out(filename);
    out << "index,initial,filtered\n";
    for (size_t i = 0; i < initial.size(); ++i)
        out << i << "," << initial[i].real() << ","
        << filtered[i].real() << "\n";
}

class Fourier
{
public:
    static inline bool CheckPowerTwo(size_t n)
    {
        return n && ((n & (n - 1)) == 0);
    }

    static inline size_t BitReverse(size_t x, unsigned bits)
    {
        size_t y = 0;
        for (unsigned i = 0; i < bits; ++i)
        {
            y = (y << 1) | (x & 1u);
            x >>= 1u;
        }
        return y;
    }

    void PerformFFT(const vector<complex<double>>& input, vector<complex<double>>& output)
    {
        const size_t n = input.size();
        if (!CheckPowerTwo(n))
            throw runtime_error("FFT требует N как степень двойки");

        output.assign(n, { 0.0, 0.0 });
        unsigned bit_count = 0;
        while ((1u << bit_count) < n) ++bit_count;

        for (size_t i = 0; i < n; ++i)
        {
            output[BitReverse(i, bit_count)] = input[i];
        }

        for (size_t segment = 2; segment <= n; segment <<= 1)
        {
            const double angle = -2.0 * PI / static_cast<double>(segment);
            const complex<double> w_base(cos(angle), sin(angle));

            for (size_t i = 0; i < n; i += segment)
            {
                complex<double> w(1.0, 0.0);
                const size_t half_segment = segment >> 1;

                for (size_t j = 0; j < half_segment; ++j)
                {
                    const complex<double> u = output[i + j];
                    const complex<double> v = output[i + j + half_segment] * w;
                    output[i + j] = u + v;
                    output[i + j + half_segment] = u - v;
                    w *= w_base;
                }
            }
        }
    }

    void PerformIFFT(const vector<complex<double>>& input, vector<complex<double>>& output)
    {
        const size_t n = input.size();
        if (!CheckPowerTwo(n))
            throw runtime_error("IFFT требует N как степень двойки");
        vector<complex<double>> temp(n);
        for (size_t i = 0; i < n; ++i) temp[i] = conj(input[i]);

        PerformFFT(temp, output);

        const double inv_n = 1.0 / static_cast<double>(n);
        for (size_t i = 0; i < n; ++i) output[i] = conj(output[i]) * inv_n;
    }

    void PerformConvolution(const vector<complex<double>>& vec_a,
        const vector<complex<double>>& vec_b,
        vector<complex<double>>& result)
    {
        const size_t n = vec_a.size();
        if (vec_b.size() != n) throw runtime_error("Свертка: размеры должны совпадать");
        if (!CheckPowerTwo(n)) throw runtime_error("Свертка: N должна быть степенью двойки");

        vector<complex<double>> transformed_a, transformed_b;
        PerformFFT(vec_a, transformed_a);
        PerformFFT(vec_b, transformed_b);

        for (size_t i = 0; i < n; ++i) transformed_a[i] *= transformed_b[i];

        PerformIFFT(transformed_a, result);
    }
};

class VectorOperations
{
public:
    void ShiftVector(int shift, const vector<complex<double>>& source, vector<complex<double>>& destination)
    {
        int n = (int)source.size();
        destination.clear(); destination.resize(n);

        for (int i = 0; i < n; i++)
        {
            if (i - shift < 0)
                destination[i] = source[i - shift + n];
            else
                destination[i] = source[i - shift];
        }
    }

    void ReduceVector(int factor, const vector<complex<double>>& source, vector<complex<double>>& destination)
    {
        int step = int(pow(2.0, factor));
        int new_size = (int)source.size() / step;
        destination.clear();
        destination.resize(new_size);
        for (int i = 0; i < new_size; i++)
        {
            destination[i] = source[i * step];
        }
    }

    void ExpandVector(int factor, const vector<complex<double>>& source, vector<complex<double>>& destination)
    {
        int step = int(pow(2.0, factor));
        int new_size = (int)source.size() * step;
        destination.clear();
        destination.resize(new_size);
        for (int i = 0; i < new_size; i++)
        {
            if (i % step == 0) destination[i] = source[i / step];
            else destination[i] = 0;
        }
    }

    complex<double> ComputeDotProduct(const vector<complex<double>>& v1, const vector<complex<double>>& v2)
    {
        int n = (int)v1.size();
        complex<double> sum(0.0, 0.0);

        for (int i = 0; i < n; i++)
            sum += v1[i] * conj(v2[i]);

        return sum;
    }
};

enum class WaveletType
{
    HAAR = 0,
    SHANNON = 1,
    DAUBECHIES6 = 2,
};

class WaveletProcessor
{
private:
    vector<complex<double>> wavelet_U, wavelet_V;
    vector<vector<complex<double>>> filter_f, filter_g;

public:
    WaveletProcessor(int data_size, WaveletType type)
    {
        const int n = data_size;
        if (n <= 0) throw runtime_error("WaveletProcessor: N должно быть положительным");

        wavelet_U.assign(n, complex<double>(0.0, 0.0));
        wavelet_V.assign(n, complex<double>(0.0, 0.0));

        switch (type)
        {
        case WaveletType::SHANNON:
        {
            if (n % 4 != 0)
                throw runtime_error("Базис Шеннона: N % 4 != 0");

            wavelet_U[0] = wavelet_V[0] = 1.0 / sqrt(2.0);

            for (int i = 1; i < n; ++i)
            {
                const double denominator = sin(PI * i / n);
                if (abs(denominator) < MIN_VALUE)
                    throw runtime_error("Базис Шеннона: деление на ноль");

                const double a = sqrt(2.0) / n * cos(PI * i / n) * sin(PI * i / 2.0) / denominator;
                const double b = -sqrt(2.0) / n * sin(PI * i / n) * sin(PI * i / 2.0) / denominator;

                const complex<double> value(a, b);
                wavelet_U[i] = value;
                wavelet_V[i] = ((i % 2) ? -1.0 : 1.0) * value;
            }
            break;
        }

        case WaveletType::HAAR:
        {
            if (n % 2 != 0)
                throw runtime_error("Базис Хаара: N должно быть четным");

            const double scale = 1.0 / sqrt(2.0);
            wavelet_U.assign(n, complex<double>(0.0, 0.0));
            wavelet_V.assign(n, complex<double>(0.0, 0.0));

            wavelet_U[0] = scale; wavelet_U[1] = scale;
            wavelet_V[0] = scale; wavelet_V[1] = -scale;
            break;
        }

        case WaveletType::DAUBECHIES6:
        {
            if (n <= 6)
                throw runtime_error("Базис D6: N должно быть > 6");
            if (n % 2 != 0)
                throw runtime_error("Базис D6: N должно быть четным");

            const double sqrt10 = sqrt(10.0);
            const double a_val = 1.0 - sqrt10;
            const double b_val = 1.0 + sqrt10;
            const double c_val = sqrt(5.0 + 2.0 * sqrt10);
            const double coeff = sqrt(2.0) / 32.0;

            wavelet_U.assign(n, complex<double>(0.0, 0.0));
            wavelet_V.assign(n, complex<double>(0.0, 0.0));

            wavelet_U[0] = coeff * (b_val + c_val);
            wavelet_U[1] = coeff * (2.0 * a_val + 3.0 * b_val + 3.0 * c_val);
            wavelet_U[2] = coeff * (6.0 * a_val + 4.0 * b_val + 2.0 * c_val);
            wavelet_U[3] = coeff * (6.0 * a_val + 4.0 * b_val - 2.0 * c_val);
            wavelet_U[4] = coeff * (2.0 * a_val + 3.0 * b_val - 3.0 * c_val);
            wavelet_U[5] = coeff * (b_val - c_val);

            wavelet_V[0] = -wavelet_U[1];
            wavelet_V[1] = wavelet_U[0];

            wavelet_V[n - 4] = -wavelet_U[5];
            wavelet_V[n - 3] = wavelet_U[4];
            wavelet_V[n - 2] = -wavelet_U[3];
            wavelet_V[n - 1] = wavelet_U[2];

            break;
        }

        default:
            throw runtime_error("WaveletProcessor: неизвестный тип вейвлета");
        }
    }

    void DecomposeSignal(int level,
        const vector<complex<double>>& signal,
        vector<complex<double>>& psi_coeffs,
        vector<complex<double>>& phi_coeffs)
    {
        if (static_cast<int>(signal.size()) != static_cast<int>(wavelet_U.size()))
            throw runtime_error("DecomposeSignal: размер сигнала не совпадает");

        VectorOperations ops;

        vector<vector<complex<double>>> psi_functions, phi_functions;
        GetBasisFunctions(level, psi_functions, phi_functions);

        const int m = static_cast<int>(psi_functions.size());

        psi_coeffs.clear();
        phi_coeffs.clear();
        psi_coeffs.reserve(m);
        phi_coeffs.reserve(m);

        for (int k = 0; k < m; ++k)
        {
            psi_coeffs.push_back(ops.ComputeDotProduct(signal, psi_functions[k]));
            phi_coeffs.push_back(ops.ComputeDotProduct(signal, phi_functions[k]));
        }
    }

    void ReconstructSignal(int level,
        const vector<complex<double>>& psi_coeffs,
        const vector<complex<double>>& phi_coeffs,
        vector<complex<double>>& low_part,
        vector<complex<double>>& high_part,
        vector<complex<double>>& full_signal)
    {
        vector<vector<complex<double>>> psi_functions, phi_functions;
        GetBasisFunctions(level, psi_functions, phi_functions);

        const int m = static_cast<int>(psi_functions.size());
        const int n = static_cast<int>(wavelet_U.size());

        if (static_cast<int>(psi_coeffs.size()) != m || static_cast<int>(phi_coeffs.size()) != m)
            throw runtime_error("ReconstructSignal: размер коэффициентов не совпадает");

        low_part.clear(); high_part.clear(); full_signal.clear();
        low_part.reserve(n); high_part.reserve(n); full_signal.reserve(n);

        for (int i = 0; i < n; ++i)
        {
            complex<double> low_val(0.0, 0.0);
            complex<double> high_val(0.0, 0.0);

            for (int k = 0; k < m; ++k)
            {
                low_val += phi_coeffs[k] * phi_functions[k][i];
                high_val += psi_coeffs[k] * psi_functions[k][i];
            }

            low_part.push_back(low_val);
            high_part.push_back(high_val);
            full_signal.push_back(low_val + high_val);
        }
    }

private:
    void BuildFilterSystem(int levels)
    {
        if (levels <= 0) throw runtime_error("BuildFilterSystem: levels должно быть положительным");

        VectorOperations ops;
        const int n = static_cast<int>(wavelet_U.size());

        vector<vector<complex<double>>> U_filters(levels), V_filters(levels);
        U_filters[0] = wavelet_U;
        V_filters[0] = wavelet_V;

        for (int i = 1; i < levels; ++i)
        {
            const int factor = static_cast<int>(pow(2.0, i));
            if (n % factor != 0)
                throw runtime_error("BuildFilterSystem: N должно делиться на 2^i для всех уровней");

            const int elem_count = n / factor;
            U_filters[i].assign(elem_count, complex<double>(0.0, 0.0));
            V_filters[i].assign(elem_count, complex<double>(0.0, 0.0));

            for (int m = 0; m < elem_count; ++m)
            {
                for (int k = 0; k < factor; ++k)
                {
                    const int index = m + k * (n / factor);
                    U_filters[i][m] += U_filters[0][index];
                    V_filters[i][m] += V_filters[0][index];
                }
            }
        }

        Fourier transformer;

        vector<complex<double>> upsampled_U, upsampled_V;

        filter_f.resize(levels);
        filter_g.resize(levels);

        filter_f[0] = V_filters[0];
        filter_g[0] = U_filters[0];

        for (int i = 1; i < levels; ++i)
        {
            ops.ExpandVector(i, U_filters[i], upsampled_U);
            ops.ExpandVector(i, V_filters[i], upsampled_V);

            transformer.PerformConvolution(filter_g[i - 1], upsampled_V, filter_f[i]);
            transformer.PerformConvolution(filter_g[i - 1], upsampled_U, filter_g[i]);
        }
    }

    void GetBasisFunctions(int level,
        vector<vector<complex<double>>>& psi_functions,
        vector<vector<complex<double>>>& phi_functions)
    {
        if (level <= 0) throw runtime_error("GetBasisFunctions: level должно быть >= 1");

        VectorOperations ops;
        const int n = static_cast<int>(wavelet_U.size());
        const int step_size = static_cast<int>(pow(2.0, level));

        if (n % step_size != 0)
            throw runtime_error("GetBasisFunctions: N должно делиться на 2^level");

        const int basis_count = n / step_size;

        if (static_cast<int>(filter_g.size()) < level)
            BuildFilterSystem(level);

        psi_functions.resize(basis_count);
        phi_functions.resize(basis_count);

        for (int i = 0; i < basis_count; ++i)
        {
            const int shift_val = step_size * i;
            ops.ShiftVector(shift_val, filter_f[level - 1], psi_functions[i]);
            ops.ShiftVector(shift_val, filter_g[level - 1], phi_functions[i]);
        }
    }
};

int main()
{
    setlocale(LC_ALL, "Ru");

    const int exponent_val = 10;
    const int point_count = 1024;

    const double amplitude = 2.12;
    const double noise_level = 0.12;
    const int base_frequency = 2;
    const int noise_frequency = 183;
    const double phase_value = PI / 2.0;

    const int total_levels = 4;

    vector<cd> pure_signal_p2, noise_p2, full_signal_p2;
    CreateSignalP2(point_count, amplitude, noise_level, noise_frequency,
        pure_signal_p2, noise_p2, full_signal_p2);
    SaveSignalData("p2_signal.csv", pure_signal_p2, noise_p2, full_signal_p2);

    vector<WaveletType> wavelet_types = {
        WaveletType::HAAR,
        WaveletType::SHANNON,
        WaveletType::DAUBECHIES6
    };

    for (auto wtype : wavelet_types)
    {
        const string wname = WaveletName(wtype);
        cout << "   Базис: " << wname << "\n";

        WaveletProcessor processor(point_count, wtype);

        for (int level = 1; level <= total_levels; ++level)
        {
            vector<cd> psi_coeffs, phi_coeffs;
            processor.DecomposeSignal(level, full_signal_p2, psi_coeffs, phi_coeffs);
            SaveCoefficients("p2_" + wname + "_stage" + to_string(level) + "_coef.csv",
                psi_coeffs, phi_coeffs);

            vector<cd> low_part, high_part, reconstructed;
            processor.ReconstructSignal(level, psi_coeffs, phi_coeffs,
                low_part, high_part, reconstructed);
            SaveReconstructionData(
                "p2_" + wname + "_stage" + to_string(level) + "_PQ_recovery.csv",
                full_signal_p2, low_part, high_part, reconstructed
            );

            if (level == 2)
            {
                vector<cd> filtered_psi = psi_coeffs;
                for (auto& coeff : filtered_psi) coeff = 0.0;

                vector<cd> low_filt, high_filt, reconstructed_filt;
                processor.ReconstructSignal(level, filtered_psi, phi_coeffs,
                    low_filt, high_filt, reconstructed_filt);
                SaveFilterResult(
                    "p2_" + wname + "_stage2_filtered.csv",
                    full_signal_p2, reconstructed_filt
                );
            }
        }
    }

    vector<cd> pure_signal_p6, noise_p6, full_signal_p6;
    CreateSignalP6(point_count, amplitude, noise_level,
        base_frequency, noise_frequency, phase_value,
        pure_signal_p6, noise_p6, full_signal_p6);
    SaveSignalData("p6_signal.csv", pure_signal_p6, noise_p6, full_signal_p6);
    cout << "   p6_signal.csv сохранен\n";

    for (auto wtype : wavelet_types)
    {
        const string wname = WaveletName(wtype);
        cout << "   Базис: " << wname << "\n";

        WaveletProcessor processor(point_count, wtype);

        for (int level = 1; level <= total_levels; ++level)
        {
            vector<cd> psi_coeffs, phi_coeffs;
            processor.DecomposeSignal(level, full_signal_p6, psi_coeffs, phi_coeffs);
            SaveCoefficients("p6_" + wname + "_stage" + to_string(level) + "_coef.csv",
                psi_coeffs, phi_coeffs);

            vector<cd> low_part, high_part, reconstructed;
            processor.ReconstructSignal(level, psi_coeffs, phi_coeffs,
                low_part, high_part, reconstructed);
            SaveReconstructionData(
                "p6_" + wname + "_stage" + to_string(level) + "_PQ_recovery.csv",
                full_signal_p6, low_part, high_part, reconstructed
            );
        }
    }
}