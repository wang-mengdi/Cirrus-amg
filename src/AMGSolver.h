#pragma once

#include "PoissonGrid.h"
#include <vector>

struct SolveProfile {
    bool enable_timing = false;
    double t_smooth_ms = 0.0;
    double t_coarsest_ms = 0.0;
    double t_restrict_fas_ms = 0.0;
    double t_prolong_ms = 0.0;
    double t_matvec_ms = 0.0;
    double t_krylov_vec_ms = 0.0;
    double t_total_ms = 0.0;
    std::vector<double> residual_history;

    void reset(bool timing = false) {
        enable_timing = timing;
        t_smooth_ms = 0.0;
        t_coarsest_ms = 0.0;
        t_restrict_fas_ms = 0.0;
        t_prolong_ms = 0.0;
        t_matvec_ms = 0.0;
        t_krylov_vec_ms = 0.0;
        t_total_ms = 0.0;
        residual_history.clear();
    }
};

__global__ void CoarsenOffDiagCoefficientsOneStepKernel(HATileAccessor<Tile> acc, HATileInfo<Tile>* fine_tiles, int fine_subtree_level, uint8_t fine_tile_types, int fine_u_channel, int coarse_u_channel, Tile::T R_mat_coeff, uint8_t cell_types, bool additive);
void PrepareLaplacianSystemFromLeafAndGhostCellTypesAndFaceCoeffs(HADeviceGrid<Tile>& grid, const int coeff_channel, const T R_matrix_coeff);
void CoarsenTypesAndAMGCoeffs(HADeviceGrid<Tile>& grid, const int coeff_channel, const T R_matrix_coeff);

void AMGFullNegativeLaplacianOnLeafs(HADeviceGrid<Tile>& grid, const int x_channel, const int coeff_channel, const int Ax_channel);

//AMGAddGradientToFace does not consider face coeffs.
void AMGAddGradientToFace(HADeviceGrid<Tile>& grid, int subtree_level, uint8_t launch_tile_types, int x_channel, int coeff_channel, int u_channel);
void AMGAddFaceWeightedGradientToFace(HADeviceGrid<Tile>& grid, int subtree_level, uint8_t launch_tile_types, int x_channel, int coeff_channel, int u_channel);
//does not consider face coeffs. This should be used in projection to take Neumann faces into account
void AMGVolumeWeightedDivergenceWithoutCoeffOnLeafs(HADeviceGrid<Tile>& grid, int u_channel, int x_channel);
void AMGVolumeWeightedDivergenceOnLeafs(HADeviceGrid<Tile>& grid, int u_channel, int coeff_channel, int x_channel);

void GaussSeidelAMG(int iters, int order, HADeviceGrid<Tile>& grid, const int level, const int x_channel, const int coeff_channel, const int rhs_channel, const double omega);
void ResidualAndRestrictAMG(HADeviceGrid<Tile>& grid, int fine_x_channel, int fine_coeff_channel, int fine_rhs_channel, int coarse_x_channel, int coarse_residual_channel, int level, uint8_t launch_tile_types, T residual_op_coeff);
void FASSaveSolutionAndUpdateSource128(HADeviceGrid<Tile>& grid, int level, int x_channel, int coeff_channel, int rhs_channel, int x0_channel);
void FASProlongateAndUpdateAMG128(HADeviceGrid<Tile>& grid, int coarse_x_channel, int coarse_x0_channel, int fine_x_channel, int fine_level, T prolong_coeff);

class AMGSolver {
public:
    //T one_over_alpha = 1.0;//somehow only 1.0 works for multiple-level
    //T one_over_alpha = 1.0 / 8 * 8;
    //T one_over_alpha = 1.0 / 2;

    T R_matrix_coeff = 1.0;
	T R_restrict_coeff = 1.0;
    T prolong_coeff = 1.0; // 2 is better but does not work for cross-levels
    //T prolong_coeff = 2; // 2 is better but
    int mu_cycle_repeat_times = 2;
    int precond_type = 0; // 0 = FASMuCycle, 1 = VCycle, 2 = muCycle
    T omega = 1.5; // update coefficient in Gauss-Seidel

    AMGSolver(int _coeff_channel, T _R_matrix_coeff = 1, T _R_restrict_coeff = 1, T _P_coeff = 1) : d_tmp(7), coeff_channel(_coeff_channel),
        R_matrix_coeff(_R_matrix_coeff), R_restrict_coeff(_R_restrict_coeff), prolong_coeff(_P_coeff)
    {
        gamma_d = thrust::raw_pointer_cast(d_tmp.data());
        beta_d = gamma_d + 1;
        alpha_d = gamma_d + 2;
        gamma_old_d = gamma_d + 3;
        fp_d = gamma_d + 4;
		mean_d = gamma_d + 5;
		count_d = gamma_d + 6;
    }

	void prepareTypesAndCoeffs(HADeviceGrid<Tile>& grid);

    void VCycle(HADeviceGrid<Tile>& grid, const int x_channel, const int f_channel, const int rhs_channel, const int coeff_channel, int level_iters, int coarsest_iters);

    void muCycleStep(int current_level, int repeat_times, HADeviceGrid<Tile>& grid, const int x_channel, const int f_channel, const int rhs_channel, const int coeff_channel, int level_iters, int coarsest_iters);
    void muCycle(int repeat_times, HADeviceGrid<Tile>& grid, const int x_channel, const int f_channel, const int rhs_channel, const int coeff_channel, int level_iters, int coarsest_iters);
    void FASMuCycleStep(int current_level, int repeat_times, HADeviceGrid<Tile>& grid, const int x_channel, const int rhs_channel, const int x0_channel, const int coeff_channel, int level_iters, int coarsest_iters, SolveProfile* profile = nullptr);
	void FASMuCycle(int repeat_times, HADeviceGrid<Tile>& grid, const int x_channel, const int rhs_channel, const int x0_channel, const int coeff_channel, int level_iters, int coarsest_iters, SolveProfile* profile = nullptr);
    void applyPreconditioner(HADeviceGrid<Tile>& grid, int level_iters, int coarsest_iters, SolveProfile* profile = nullptr);
	std::tuple<int, double> FASMuCycleSolve(int repeat_times, HADeviceGrid<Tile>& grid, bool verbose, int max_iters, double relative_tolerance, int level_iters, int coarsest_iters);

    void FASFCycle(HADeviceGrid<Tile>& grid, const int x_channel, const int rhs_channel, const int x0_channel, const int coeff_channel, int level_iters, int coarsest_iters);
    //std::tuple<int, double> FASFCycleSolve(HADeviceGrid<Tile>& grid, bool verbose, int max_iters, double relative_tolerance, int level_iters, int coarsest_iters);

    //solve -lap(x_channel)=b_channel
    //b channel will be modified
    //return: (num_iters, relative_residual)
    //if sync_stride is 0 or -1, we will not perform synced dot and just do max_iters
    //in this case, the returned value will be [max_iters, -1] 
    std::tuple<int, double> solve(HADeviceGrid<Tile>& grid, bool verbose, int max_iters, double relative_tolerance, int level_iters, int coarsest_iters, int sync_stride, bool is_pure_neumann, SolveProfile* profile = nullptr);
    std::tuple<int, double> solveFGMRES(HADeviceGrid<Tile>& grid, bool verbose, int max_iters, int restart_m, double relative_tolerance, int level_iters, int coarsest_iters, bool is_pure_neumann, SolveProfile* profile = nullptr);
    std::tuple<int, double> solveBiCGStab(HADeviceGrid<Tile>& grid, bool verbose, int max_iters, double relative_tolerance, int level_iters, int coarsest_iters, bool is_pure_neumann, SolveProfile* profile = nullptr);

    int coeff_channel;//face coefficient channel
    DeviceReducer<double> cnt_reducer;
    thrust::device_vector<double> d_tmp;
    double* gamma_d;
    double* beta_d;
    double* alpha_d;
    double* gamma_old_d;
    double* fp_d;
	double* mean_d;
    double* count_d;
};

