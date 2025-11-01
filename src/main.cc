#include <iostream>
#include <vector>
#include <optional>
#include <functional>
#include <chrono>
#include <random>

template <typename ResultType>
struct TimedResult {
    ResultType result;
    long long runtime_us;
};

template <typename T>
T dot_naive(const std::vector<T>& a, const std::vector<T>& b){
    size_t d_a = a.size(), d_b = b.size();
    if(d_a != d_b){
        throw std::domain_error("Matricies must be of equal size");
    }

    T sum = 0;
    for(size_t i = 0; i < d_a; ++i){
        sum += a[i] * b[i];
    }
    return sum;
}

template <typename T>
std::vector<std::vector<T>> dot_2d_naive(const std::vector<std::vector<T>>& a, const std::vector<std::vector<T>>& b){
    size_t d_ay = a.size(), d_by = b.size();
    size_t d_ax = a[0].size(), d_bx = b[0].size();
    if(d_ax != d_by)
        throw std::domain_error("Matrix a must share x dimension with matrix b's y dimension");

    // Vec<Vec<T>> = vec(rows, vec(cols, init_value))
    std::vector<std::vector<T>> res(d_ay, std::vector<T>(d_bx, T(0)));
    for(size_t i = 0; i < d_ay; ++i){
        for(size_t j = 0; j < d_bx; j++){
            for(size_t k = 0; k < d_ax; k++)
                res[i][j] += a[i][k] * b[k][j];
        }
    }

    return res;
}

template <typename T>
std::vector<std::vector<T>> dot_2d_row_major(
    const std::vector<std::vector<T>>& a, 
    const std::vector<std::vector<T>>& b
) {
    /*
        Attempt to utilize cache lines for optimizing dot product code. 

        Assuming x86-64 arch, most CPUs have ~64 bytes per cache line.

        How many values can fit into a given cache line:
            - 2x float32
            - 4x float16
            - 8x float8
    */

    size_t d_ay = a.size(), d_by = b.size();
    size_t d_ax = a[0].size(), d_bx = b[0].size();

    if(d_ax != d_by)
        throw std::domain_error("Matrix a must share x dimension with matrix b's y dimension");

    std::vector<std::vector<T>> res(d_ay, std::vector<T>(d_bx, T(0)));
    for(size_t i = 0; i < d_ay; i++){
        for(size_t j = 0 ; j < d_bx; j++){
            for(size_t k = 0 ; k < d_ax; k++){
                res[i][j] += a[i][k] * b[i][k];
            }
        }
    }

    return res;
}

template <typename T>
std::vector<T> dot_2d_row_major_flat(
    const std::vector<T>& a,
    const std::vector<T>& b,
    const size_t& rows_a,
    const size_t& cols_a,  
    const size_t& rows_b, 
    const size_t& cols_b
) {

    if (cols_a != rows_b)
        throw std::invalid_argument("Matrix dimension mismatch: cols(A) != rows(B)");
    

    std::vector<T> res(rows_a * cols_b);
    for(size_t i = 0 ; i < rows_a; i++){
        for(size_t j = 0 ; j < cols_b; j++){
            T sum = 0;
            for(size_t k = 0; k < cols_a; k++){
                sum += a[i*cols_a + k] * b[k*cols_b + j];
            }
            res[i * cols_b + j] = sum;
        }
    }

    return res;
}

template <typename T>
std::vector<T> dot_2d_row_major_flat_transposed(
    const std::vector<T>& a,
    const std::vector<T>& b,
    const size_t& rows_a, 
    const size_t& cols_a,
    const size_t& rows_b,
    const size_t& cols_b
){
    std::vector<T> res(rows_a * cols_b);
    for(size_t i = 0 ; i < rows_a; i++){
        for(size_t j = 0 ; j < cols_b; j++){
            T sum = 0;
            for(size_t k = 0; k < cols_a; k++){
                sum += a[i*cols_a + k] * b[i*rows_b + k];
            }
            res[i*cols_b + j] = sum;
        }
    }

    return res;
}


// template <typename T>
// std::vector<T> dot_2d_row_major_flat_tiled(
//     const std::vector<T>& a,
//     const std::vector<T>& b,
//     const size_t& rows, 
//     const size_t& cols
// ){
//     const size_t BLOCK = 64; // Cache line

//     for(size_t ii = 0; ii < rows; ii += BLOCK){
//         for(size_t jj = 0; jj < cols; jj += j);
//     }
// }




template <typename T>
void print_vec(const std::vector<T>& vec, std::optional<std::string> name) {

    if(name.has_value())
        std::cout << "Vector " << name.value() << ":" << std::endl;

    for(size_t i = 0; i < vec.size(); ++i)
        std::cout << vec[i] << ", ";
    
    std::cout << "]" << std::endl;
}

template <typename T> 
void print_2d_vec(const std::vector<std::vector<T>>& vec, std::optional<std::string> name){
    
    if(name.has_value())
        std::cout << "Matrix " << name.value() << ":" << std::endl;

    
    for(size_t i = 0 ; i < vec.size(); ++i){
        std::cout << "[";
        for(size_t j = 0 ; j < vec[0].size(); ++j){
            std::cout << vec[i][j], ", ";
        }
        std::cout << "]" << std::endl;
    }
}

template <typename Func, typename ... Args>
auto time_it(std::optional<std::string> name, Func&& func, Args&&... args){
    auto time_start = std::chrono::high_resolution_clock::now();
    auto result = std::invoke(std::forward<Func>(func), std::forward<Args>(args)...);
    auto time_end = std::chrono::high_resolution_clock::now();

    std::string opt_name = "";
    if(name.has_value())
        opt_name = name.value();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(time_end - time_start);

    return TimedResult<decltype(result)>{ std::move(result), duration.count() };
}

template <typename T>
std::vector<std::vector<T>> transpose(const std::vector<std::vector<T>>& src) {
    const size_t rows = src.size();
    const size_t cols = src[0].size();
    std::vector<std::vector<T>> dst(cols, std::vector<T>(rows, T{}));

    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            dst[j][i] = src[i][j];

    return dst;
}


template <typename T>
void vec_random(std::vector<T>& vec){
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<T> dist(0.0f, 1.0f);
    for(size_t i = 0 ; i < vec.size(); i++){
        vec[i] = dist(gen);
    }
}

template <typename T>
void vec_2d_random(std::vector<std::vector<T>>& vec) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<T> dist(0.0f, 1.0f);
    for(size_t i = 0 ; i < vec.size(); i++){
        for(size_t j = 0 ; j < vec[0].size(); j++)
            vec[i][j] = dist(gen);
    }
}

template <typename T>
double mean(const std::vector<T>& vec){
    double mean = 0.0f;
    for(size_t i = 0 ; i < vec.size(); i++){
        mean += vec[i];
    }
    return mean / vec.size();
}

template <typename T>
double variation_population(const std::vector<T>& vec){
    double m = mean(vec);

    double sum = 0.0f; 
    for(size_t i = 0 ; i < vec.size(); i++){
        sum += (vec[i] - m) * (vec[i] - m);
    }
    return sum / vec.size();
}

double std_dev(double variance){
    return std::sqrt(variance);
}

template <typename T>
void validate(const std::vector<std::vector<T>>& a, const std::vector<std::vector<T>>& b, const size_t& ROWS, const size_t& COLS){
    if(a[0][0] != b[0][0] || a[ROWS-1][COLS-1] != b[ROWS-1][COLS-1]){
        std::cout << "Matricies do not match:\t\na[0][0] - b[0][0]: " << a[0][0] << " - " << b[ROWS-1][COLS-1] << "\t\na[ROWS-1][COLS-1] - b[ROWS-1][COLS-1]: " << a[ROWS-1][COLS-1] << " - " << b[ROWS-1][COLS-1] << std::endl;
        throw std::exception();
    }
}

template <typename T>
void validate(const std::vector<T>&a, const std::vector<T>& b, const size_t& ROWS, const size_t& COLS){
    if(a[0] != b[0] || a[ROWS * COLS - 1] != b[ROWS * COLS - 1])
        throw std::exception();
}

template <typename T>
std::vector<T> make_flat(const std::vector<std::vector<T>>& vec){
    std::vector<T> res = std::vector<T>(vec.size() * vec[0].size());
    for(const auto& inner_vector : vec){
        res.insert(res.end(), inner_vector.begin(), inner_vector.end());
    }
    return res;
}

int main() {

    const size_t ROWS = 100, COLS = 100;
    const size_t NUM_RUNS = 1;

    auto a = std::vector(ROWS, std::vector(COLS, 0.0f));
    auto b = std::vector(ROWS, std::vector(COLS, 0.0f));
    auto b_t = transpose(b);
    auto a_flat = make_flat(a);
    auto b_flat = make_flat(b);
    auto b_t_flat = make_flat(b_t);

    vec_2d_random(a);
    vec_2d_random(b);

    // Add Result collectors here.
    std::vector<long long> naive_results(NUM_RUNS);
    std::vector<long long> row_major_results(NUM_RUNS);
    std::vector<long long> row_major_flat_results(NUM_RUNS);
    std::vector<long long> row_major_flat_t_results(NUM_RUNS);

    for(size_t i = 0 ; i < NUM_RUNS; i++){
        if(i % 100 == 0)
            std::cout << "Iteration: " << i << std::endl;

        // Time methods here
        auto res_naive              = time_it("2d Dot Product Naive", dot_2d_naive<float>, a, b);
        auto res_row_major          = time_it("2d dot row-major", dot_2d_row_major<float>, a, b_t);
        auto res_row_major_flat     = time_it("2d Dot row-major flat", dot_2d_row_major_flat<float>, a_flat, b_flat, ROWS, COLS, COLS, ROWS);
        auto res_row_major_t_flat   = time_it("2d Dot row-major transposed flat", dot_2d_row_major_flat<float>, a_flat, b_t_flat, ROWS, COLS, COLS, ROWS);

        // Validate and add results
        auto res_naive_flat = make_flat(res_naive.result);

        validate(res_naive.result, res_row_major.result, ROWS, COLS);
        validate(res_naive_flat, res_row_major_flat.result, ROWS, COLS);
        validate(res_naive_flat, res_row_major_t_flat.result, ROWS, COLS);

        naive_results[i] = res_naive.runtime_us;
        row_major_results[i] = res_row_major.runtime_us;
        row_major_flat_results[i] = res_row_major_flat.runtime_us;
    }

    auto mean_naive     = mean(naive_results);
    auto mean_row_major = mean(row_major_results);
    auto mean_row_flat  = mean(row_major_flat_results);

    auto variance_naive     = variation_population(naive_results);
    auto variance_row_major = variation_population(row_major_results);
    auto variance_row_flat  = variation_population(row_major_flat_results);


    auto std_dev_naive     = std_dev(variance_naive);
    auto std_dev_row_major = std_dev(variance_row_major);
    auto std_dev_row_flat  = std_dev(variance_row_flat);

    std::cout << "Finale\n";
    std::cout << "Naive 2D Dot Runtime:\nMean: " << mean_naive << "\nVariance: " << variance_naive << "\nStd Dev: " << std_dev_naive << std::endl;
    std::cout << "Row Major 2D Dot Runtime:\nMean: " << mean_row_major << "\nVariance: " << variance_row_major << "\nStd Dev: " << std_dev_row_major << std::endl;  
    std::cout << "Row Major 1D Dot Runtime:\nMean: " << mean_row_flat << "\nVariance: " << variance_row_flat << "\nStd Dev: " << std_dev_row_flat << std::endl;  



    return 0;
}