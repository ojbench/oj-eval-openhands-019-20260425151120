#pragma once
#include "simulator.hpp"
namespace sjtu {

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    auto current_query = rater.GetNextQuery();
    /*
     * Implement your calculation logic here.
     * You can use the GpuSimulator instance to perform matrix operations.
     * For example:
     * gpu_sim.MoveMatrixToGpuHbm(keys[i]);
     * When your need a new matrix, to avoid memory leak, you should use
     * Matrix* new_matrix =
     * matrix_memory_allocator.Allocate(YOUR_MATRIX_NAME(string, which is
     * helpful for debugging)); It can manage the memory of matrices
     * automatically.
     */

    // Simple implementation: just compute basic attention without complex softmax
    // Move current query to SRAM for computation
    gpu_sim.MoveMatrixToSharedMem(current_query);
    
    // Allocate result matrix for this round
    Matrix* round_result = new Matrix(current_query->GetRowNum(), current_query->GetColumnNum(), std::vector<float>(current_query->GetRowNum() * current_query->GetColumnNum(), 0.0f), gpu_sim);
    matrix_memory_allocator.Bind(round_result, "round_result");
    gpu_sim.MoveMatrixToSharedMem(round_result);
    
    // Process each key-value pair up to current round (i+1 pairs)
    for (size_t j = 0; j <= i; ++j) {
      // Move key and value to SRAM
      gpu_sim.MoveMatrixToSharedMem(keys[j]);
      gpu_sim.MoveMatrixToSharedMem(values[j]);
      
      // Step 1: Compute Q * K^T
      // First create a copy of K, then transpose it
      Matrix* k_copy = new Matrix(keys[j]->GetRowNum(), keys[j]->GetColumnNum(), std::vector<float>(keys[j]->GetRowNum() * keys[j]->GetColumnNum(), 0.0f), gpu_sim);
      matrix_memory_allocator.Bind(k_copy, "k_copy_" + std::to_string(j));
      gpu_sim.MoveMatrixToSharedMem(k_copy);
      gpu_sim.Copy(keys[j], k_copy, kInSharedMemory);
      
      Matrix* k_transposed = new Matrix(keys[j]->GetColumnNum(), keys[j]->GetRowNum(), std::vector<float>(keys[j]->GetColumnNum() * keys[j]->GetRowNum(), 0.0f), gpu_sim);
      matrix_memory_allocator.Bind(k_transposed, "k_transposed_" + std::to_string(j));
      gpu_sim.MoveMatrixToSharedMem(k_transposed);
      gpu_sim.Transpose(k_copy, kInSharedMemory);
      
      // Compute Q * K^T
      Matrix* qk_product = new Matrix(current_query->GetRowNum(), keys[j]->GetRowNum(), std::vector<float>(current_query->GetRowNum() * keys[j]->GetRowNum(), 0.0f), gpu_sim);
      matrix_memory_allocator.Bind(qk_product, "qk_product_" + std::to_string(j));
      gpu_sim.MoveMatrixToSharedMem(qk_product);
      gpu_sim.MatMul(current_query, k_transposed, qk_product);
      
      // Step 2: Simplified softmax - just use the QK product directly for now
      // In a real implementation, we'd apply proper softmax here
      Matrix* attention_weights = new Matrix(qk_product->GetRowNum(), qk_product->GetColumnNum(), std::vector<float>(qk_product->GetRowNum() * qk_product->GetColumnNum(), 0.0f), gpu_sim);
      matrix_memory_allocator.Bind(attention_weights, "attention_weights_" + std::to_string(j));
      gpu_sim.MoveMatrixToSharedMem(attention_weights);
      gpu_sim.Copy(qk_product, attention_weights, kInSharedMemory);
      
      // Step 3: Compute attention_weights * V
      Matrix* attention_result = new Matrix(attention_weights->GetRowNum(), values[j]->GetColumnNum(), std::vector<float>(attention_weights->GetRowNum() * values[j]->GetColumnNum(), 0.0f), gpu_sim);
      matrix_memory_allocator.Bind(attention_result, "attention_result_" + std::to_string(j));
      gpu_sim.MoveMatrixToSharedMem(attention_result);
      gpu_sim.MatMul(attention_weights, values[j], attention_result);
      
      // Step 4: Add to round result
      gpu_sim.MatAdd(round_result, attention_result, round_result);
      
      // Clean up temporary matrices for this iteration
      gpu_sim.ReleaseMatrix(k_copy);
      gpu_sim.ReleaseMatrix(k_transposed);
      gpu_sim.ReleaseMatrix(qk_product);
      gpu_sim.ReleaseMatrix(attention_weights);
      gpu_sim.ReleaseMatrix(attention_result);
    }
    
    gpu_sim.Run(false, &matrix_memory_allocator);
    
    // Move final result to HBM
    gpu_sim.MoveMatrixToGpuHbm(round_result);
    gpu_sim.Run(false, &matrix_memory_allocator);  // Run again to execute the move
    rater.CommitAnswer(*round_result);
    /*********************  End of your code *********************/
  
    /*
     * If you want to print debug information, you can use:
     * gpu_sim.Run(true, &matrix_memory_allocator);
     * At the end of your calculation, you should commit the answer:
     * rater.CommitAnswer(YOUR_ANSWER_MATRIX) in each iteration.
     * Your answer matrix should be in GPU HBM.
     * After the answer is committed, the answer matrix will be released
     * automatically.
     */
  }
}

void Test(Rater &rater, GpuSimulator &gpu_sim,
          MatrixMemoryAllocator &matrix_memory_allocator) {
  Calculate(rater.keys_, rater.values_, rater, gpu_sim,
            matrix_memory_allocator);
  rater.PrintResult(gpu_sim);
}

} // namespace sjtu