#include "AMGSolver.h"
#include "PoissonGrid.h"
#include "CPUTimer.h"
#include "GMGSolver.h"
#include <thrust/count.h>
#include <cub/block/block_reduce.cuh>
//#include "PoissonSolverOptimized.h"

//#include "PoissonIOFunc.h"
//#include <polyscope/polyscope.h>

std::atomic<int> amg_solver_open_visualization{ 0 };

__forceinline__ __device__ T NegativeLaplacianCoeff(T h, uint8_t ttype0, uint8_t ttype1, uint8_t ctype0, const uint8_t ctype1) {
    //valid if both are leafs, or one leaf one ghost
    bool both_leafs = ((ttype0 & LEAF) && (ttype1 & LEAF));
    bool one_leaf_one_ghost = ((ttype0 & LEAF && ttype1 & GHOST) || (ttype0 & GHOST && ttype1 & LEAF));

	//valid if none of them is NEUMANN and at least is INTERIOR
    //ignore if one of them is NEUMANN
    bool has_neumann = (ctype0 & NEUMANN || ctype1 & NEUMANN);
	bool has_interior = (ctype0 & INTERIOR || ctype1 & INTERIOR);

	bool valid = (both_leafs || one_leaf_one_ghost) && !has_neumann && has_interior;
    return valid ? h : 0;
}

//will be called on fine tiles
__global__ void CoarsenOffDiagCoefficientsOneStepKernel(HATileAccessor<Tile> acc, HATileInfo<Tile>* fine_tiles, int fine_subtree_level, uint8_t fine_tile_types, int fine_u_channel, int coarse_u_channel, Tile::T R_mat_coeff, uint8_t cell_types, bool additive) {
    __shared__ T data[3][8 * 8 * 8];
    int bi = blockIdx.x, ti = threadIdx.x;
    auto& finfo = fine_tiles[bi];

    if (!(finfo.subtreeType(fine_subtree_level) & fine_tile_types)) {
        //printf("subtree type: %d, fine_tile_types: %d\n", finfo.subtreeType(fine_subtree_level), fine_tile_types);
        return;
    }
    auto& ftile = finfo.tile();

    for (int axis : {0, 1, 2}) {
        for (int i = 0; i < 4; i++) {
            int vi = i * 128 + ti;
            uint8_t ctype = ftile.type(vi);
            data[axis][vi] = (ctype & cell_types) ? ftile(fine_u_channel + axis, vi) : 0;
        }
    }
    __syncthreads();

    if (ti < 64) {
        Coord fl_ijk(ti / 16 * 2, (ti / 4) % 4 * 2, ti % 4 * 2);
        Coord fg_ijk = acc.localToGlobalCoord(finfo, fl_ijk);
        Coord cg_ijk = acc.parentCoord(fg_ijk);
        HATileInfo<Tile> cinfo; Coord cl_ijk;//coarse tile and local coord
        acc.findVoxel(finfo.mLevel - 1, cg_ijk, cinfo, cl_ijk);
        if (!cinfo.empty()) {
            auto& ctile = cinfo.tile();
            for (int axis : {0, 1, 2}) {
                T sum = 0;
                for (int jj : {0, 1}) {
                    for (int kk : {0, 1}) {
                        Coord fl1_ijk = fl_ijk + acc.rotateCoord(axis, Coord(0, jj, kk));
                        int vi1 = acc.localCoordToOffset(fl1_ijk);
                        sum += data[axis][vi1];

                        //if (cg_ijk == Coord(8, 8, 10) && cinfo.mLevel == 1) {
                        //    printf("axis %d l_ijk %d %d %d vi1 %d data %f sum %f\n", axis, fl1_ijk[0], fl1_ijk[1], fl1_ijk[2], vi1, data[axis][vi1], sum);
                        //}

                    }
                }
                
                //T coeff = finfo.mType == GHOST ? 1 : R_mat_coeff;
                T coeff = R_mat_coeff;
                if (additive) ctile(coarse_u_channel + axis, cl_ijk) += sum * coeff;
                else ctile(coarse_u_channel + axis, cl_ijk) = sum * coeff;
            }
        }

    }
}

//requires:
//1. LEAF and GHOST cell types
//2. face coefficients on LEAF and GHOST cells
//3. LEAF-NONLEAF face coeffs and NONLEAF face coeffs must be set to 0
//will calculate:
//1. off-diagonal coefficients for NONLEAF cells coarsened from LEAF/GHOST cells
//2. override LEAF face coefficients with the coarsened values if it has GHOST children
//3. calculate diagonal coefficients for all cells (LEAF, GHOST, and NONLEAF)
//4. calculate cell types of NONLEAF cells
void PrepareLaplacianSystemFromLeafAndGhostCellTypesAndFaceCoeffs(HADeviceGrid<Tile>& grid, const int coeff_channel, const T R_matrix_coeff) {
    // Pre-calculate cell types of NONLEAF cells (FINE_FIRST) before coarsening off-diagonal
    // face coefficients, so CoarsenOffDiagCoefficientsOneStepKernel never reads uninitialized
    // mCellType on NONLEAF tiles.
    grid.launchVoxelFunc(
        [=] __device__(HATileAccessor<Tile>& acc, HATileInfo<Tile>& info, const Coord& l_ijk) {
        auto& tile = info.tile();
        auto g_ijk = acc.composeGlobalCoord(info.mTileCoord, l_ijk);
        int interior_cnt = 0;
        for (int ci = 0; ci < 2; ci++) {
            for (int cj = 0; cj < 2; cj++) {
                for (int ck = 0; ck < 2; ck++) {
                    Coord cg_ijk(g_ijk[0] * 2 + ci, g_ijk[1] * 2 + cj, g_ijk[2] * 2 + ck);
                    HATileInfo<Tile> cinfo; Coord cl_ijk;
                    acc.findVoxel(info.mLevel + 1, cg_ijk, cinfo, cl_ijk);
                    if (!cinfo.empty()) {
                        interior_cnt += (cinfo.tile().type(cl_ijk) == INTERIOR);
                    }
                }
            }
        }
        tile.type(l_ijk) = interior_cnt > 0 ? INTERIOR : DIRICHLET;
    },
        -1, NONLEAF, LAUNCH_SUBTREE, FINE_FIRST);

    //accumulate face terms to NONLEAF cells
	//will override face terms of LEAF cells if they have GHOST children
    for (int i = grid.mMaxLevel; i > 0; i--) {
        int num_tiles = grid.hNumTiles[i];
        if (num_tiles > 0) {
            CoarsenOffDiagCoefficientsOneStepKernel << <num_tiles, 128 >> > (
                grid.deviceAccessor(),
                thrust::raw_pointer_cast(grid.dTileArrays[i].data()),
                i,
                LEAF | GHOST,
                coeff_channel,
                coeff_channel,
                R_matrix_coeff,
                INTERIOR | DIRICHLET | NEUMANN,
                true
                );
        }
    }

    //{
    //    //show type and coeffs on polyscope before proj
    //    polyscope::init();
    //    polyscope::removeAllStructures();
    //    auto holder = grid.getHostTileHolder(LEAF | NONLEAF | GHOST);
    //    IOFunc::AddLeveledPoissonGridCellCentersToPolyscopePointCloud(holder,
    //        { { -1,"type" }, {coeff_channel, "c0"}, {coeff_channel + 1, "c1"},{coeff_channel + 2, "c2"}, { coeff_channel + 3, "c3" } },
    //        {  });
    //    //IOFunc::AddLeveledPoissonGridCellCentersToPolyscopePointCloud(holder, { { -1,"type" }, { BufChnls::vor, "vorticity" } }, { { BufChnls::u, "velocity" } });
    //    polyscope::show();
    //}

    //calculate diagonal terms for LEAF/GHOST cells
    //calculate diagonal terms for NONLEAF cells
    //calculate cell types for NONLEAF cells
    grid.launchVoxelFunc(
        [=] __device__(HATileAccessor<Tile>&acc, HATileInfo<Tile>&info, const Coord & l_ijk) {
        auto& tile = info.tile();
        auto g_ijk = acc.composeGlobalCoord(info.mTileCoord, l_ijk);

        if (info.mType & (LEAF | GHOST)) {
            auto h = acc.voxelSize(info);
            T diag_coeff = 0;
            if (tile.type(l_ijk) & INTERIOR) {
                acc.iterateSameLevelNeighborVoxels(info, l_ijk,
                    [&]__device__(const HATileInfo<Tile>&ninfo, const Coord & nl_ijk, const int axis, const int sgn) {
                    T c0 = tile(coeff_channel + axis, l_ijk);
                    //if ninfo if empty, we regard it as DIRICHLET and has coeff -h
                    T c1 = ninfo.empty() ? -h : ninfo.tile()(coeff_channel + axis, nl_ijk);
                    T face_term = (sgn == -1) ? c0 : c1;

                    //if (ninfo.mType == GHOST) face_term /= 8;
                    //if (ninfo.mType == GHOST) face_term /= 4;

                    //{
                    //    auto g_ijk = acc.localToGlobalCoord(info, l_ijk);
                    //    if (g_ijk == Coord(146, 130, 127) || g_ijk == Coord(145, 125, 127)) {
                    //        auto ng_ijk = acc.localToGlobalCoord(ninfo, nl_ijk);
                    //        printf("g_ijk %d %d %d axis %d sgn %d ng_ijk %d %d %d c0 %f c1 %f face_term %f type %d ntype %d\n", g_ijk[0], g_ijk[1], g_ijk[2], axis, sgn, ng_ijk[0], ng_ijk[1], ng_ijk[2], c0, c1, face_term, tile.type(l_ijk), ninfo.tile().type(nl_ijk));
                    //    }

                    //}

                    diag_coeff -= face_term;
                });


                if (info.mType == LEAF) CUDA_ASSERT(diag_coeff > 0, "non-positive diagonal INTERIOR coeff %f at level %d g_ijk %d %d %d tile type %d cell type %d", diag_coeff, info.mLevel, g_ijk[0], g_ijk[1], g_ijk[2], info.mType, tile.type(l_ijk));

            }
            tile(coeff_channel + 3, l_ijk) = diag_coeff;
        }
        else {
            //coarsen diagonal terms at NONLEAF cells
            int interior_cnt = 0;
            bool has_ghost_child = false;
            uint8_t ctypes[2][2][2];
            T coff_diag[3][2][2][2];//8 children
            T diag_sum = 0;
            for (int ci = 0; ci < 2; ci++) {
                for (int cj = 0; cj < 2; cj++) {
                    for (int ck = 0; ck < 2; ck++) {
                        Coord cg_ijk(g_ijk[0] * 2 + ci, g_ijk[1] * 2 + cj, g_ijk[2] * 2 + ck);
                        HATileInfo<Tile> cinfo; Coord cl_ijk;
                        acc.findVoxel(info.mLevel + 1, cg_ijk, cinfo, cl_ijk);
                        if (!cinfo.empty()) {
                            if (cinfo.mType == GHOST) has_ghost_child = true;
                            auto& ctile = cinfo.tile();
                            diag_sum += ctile(coeff_channel + 3, cl_ijk);
                            interior_cnt += (ctile.type(cl_ijk) == INTERIOR);
                            ctypes[ci][cj][ck] = ctile.type(cl_ijk);
                            for (int axis : {0, 1, 2}) {
                                coff_diag[axis][ci][cj][ck] = ctile(coeff_channel + axis, cl_ijk);
                            }
                        }
                        else {
                            ctypes[ci][cj][ck] = DIRICHLET;
                            for (int axis : {0, 1, 2}) {
                                coff_diag[axis][ci][cj][ck] = 0;
                            }
                        }

                    }
                }
            }

            for (int ci = 0; ci < 2; ci++) {
                for (int cj = 0; cj < 2; cj++) {
                    for (int ck = 0; ck < 2; ck++) {
                        if (ctypes[0][cj][ck] == INTERIOR && ctypes[1][cj][ck] == INTERIOR) {
                            //it will be added twice
                            diag_sum += coff_diag[0][1][cj][ck];
                        }
                        if (ctypes[ci][0][ck] == INTERIOR && ctypes[ci][1][ck] == INTERIOR) {
                            //it will be added twice
                            diag_sum += coff_diag[1][ci][1][ck];
                        }
                        if (ctypes[ci][cj][0] == INTERIOR && ctypes[ci][cj][1] == INTERIOR) {
                            //it will be added twice
                            diag_sum += coff_diag[2][ci][cj][1];
                        }

                        ////seems not working
                        //Coord coff(ci, cj, ck);
                        //for (int axis : {0, 1, 2}) {
                        //    for (int sgn : {0, 1}) {
                        //        if (sgn == coff[axis]) {
                        //            //test if the child neighbors a ghost cell
                        //            Coord ncg_ijk(g_ijk[0] * 2 + ci, g_ijk[1] * 2 + cj, g_ijk[2] * 2 + ck);
                        //            ncg_ijk[axis] += (sgn == 1) ? 1 : -1;
                        //            HATileInfo<Tile> ncinfo; Coord ncl_ijk;
                        //            acc.findVoxel(info.mLevel + 1, ncg_ijk, ncinfo, ncl_ijk);
                        //            if (!ncinfo.empty() && ncinfo.mType == GHOST) {
                        //                T off0 = coff_diag[axis][ci][cj][ck];
                        //                T off1 = ncinfo.tile()(coeff_channel + axis, ncl_ijk);
                        //                T face_term = (sgn == 1) ? off1 : off0;

                        //                for (int qi : {0, 1}) {
                        //                    for (int qj : {0, 1}) {
                        //                        for (int qk : {0, 1}) {
                        //                            if (ci == qi && cj == qj && ck == qk) continue;
                        //                            if (ctypes[qi][qj][qk] == INTERIOR) {
                        //                                //diag_sum -= face_term / 8;
                        //                                diag_sum -= face_term / 4;
                        //                            }
                        //                        }
                        //                    }
                        //                }

                        //                //diag_sum -= 0.5 * (sgn == 1) ? off1 : off0;
                        //                //diag_sum += 0.5 * (sgn == 1) ? off1 : off0;
                        //                //printf("off0: %f off1: %f\n", off0, off1);
                        //            }
                        //        }
                        //    }
                        //}
                    }
                }
            }

            tile.type(l_ijk) = interior_cnt > 0 ? INTERIOR : DIRICHLET;
            tile(coeff_channel + 3, l_ijk) = diag_sum * R_matrix_coeff;
        }
    },
        -1, LEAF | GHOST | NONLEAF, LAUNCH_SUBTREE, FINE_FIRST);
}

void CoarsenTypesAndAMGCoeffs(HADeviceGrid<Tile>& grid, const int coeff_channel, const T R_matrix_coeff) {
    // Before calling this function, cell types for LEAFs must be filled
    // This function will:
    // 1. fill GHOST cell types
    // 2. calculate off-diag and diag coeffs for LEAF and GHOST cells
    // 3. calculate cell types off-diag and diag coeffs for NONLEAF cells
    // all non-zero entries in R equal to R_matrix_coeff

    //fill GHOST cell types
    grid.launchVoxelFuncOnAllTiles(
        [=] __device__(HATileAccessor<Tile>&acc, HATileInfo<Tile>&info, const Coord & l_ijk) {
        auto& tile = info.tile();
        auto g_ijk = acc.composeGlobalCoord(info.mTileCoord, l_ijk);
        auto pg_ijk = acc.parentCoord(g_ijk);
        HATileInfo<Tile> pinfo; Coord pl_ijk;
        acc.findVoxel(info.mLevel - 1, pg_ijk, pinfo, pl_ijk);
        if (!pinfo.empty()) tile.type(l_ijk) = pinfo.tile().type(pl_ijk);
        else tile.type(l_ijk) = DIRICHLET;
    }, GHOST);

    //step 2: calculate face terms on LEAF and GHOST cells, set face term to 0 for NONLEAF cells
    grid.launchVoxelFuncOnAllTiles(
        [=] __device__(HATileAccessor<Tile>&acc, HATileInfo<Tile>&info, const Coord & l_ijk) {
        auto h = acc.voxelSize(info);
        Tile& tile = info.tile();
        uint8_t ttype0 = info.mType;
        uint8_t ctype0 = tile.type(l_ijk);

        if (ttype0 == NONLEAF) {
            for (int axis : {0, 1, 2}) {
				//for non-leaf, set the face coeffs to 0, they will be accumulated later
				tile(coeff_channel + axis, l_ijk) = 0;
            }
        }
        else {
            //LEAF or GHOST

            //iterate neighbors
            acc.iterateSameLevelNeighborVoxels(info, l_ijk,
                [&]__device__(const HATileInfo<Tile>&ninfo, const Coord & nl_ijk, const int axis, const int sgn) {
                if (sgn != -1) return;

                uint8_t ttype1;
                uint8_t ctype1;
                T coeff = 0;
                if (ninfo.empty()) {
                    ttype1 = ttype0;
                    ctype1 = DIRICHLET;
                }
                else {
                    auto& ntile = ninfo.tile();
                    ttype1 = ninfo.mType;
                    ctype1 = ntile.type(nl_ijk);
                }
                coeff = NegativeLaplacianCoeff(h, ttype0, ttype1, ctype0, ctype1);
                //if (ttype0 == GHOST) coeff *= 0.5;
                tile(coeff_channel + axis, l_ijk) = -coeff;
            });
        }
    }, LEAF | GHOST | NONLEAF);

    PrepareLaplacianSystemFromLeafAndGhostCellTypesAndFaceCoeffs(grid, coeff_channel, R_matrix_coeff);
}

class AMGLaplacianTileData {
public:
    static constexpr int halo = 1;
    static constexpr int SN = 8 + halo * 2;
	uint8_t absttype[SN][SN][SN];    // tile type
    T x[SN][SN][SN];               // x channel
	T diag[8][8][8];			   // Diagonal coefficient
	T off_diag0[9][8][8];		  // Off-diagonal coefficient 0
	T off_diag1[8][9][8];		  // Off-diagonal coefficient 1
	T off_diag2[8][8][9];		  // Off-diagonal coefficient 2
    //uint8_t ttype[SN][SN][SN];    // tile type

    //they will take actual tile local coords
	__device__ uint8_t& absttypeT(Coord l_ijk) { return absttype[l_ijk[0] + halo][l_ijk[1] + halo][l_ijk[2] + halo]; }
    __device__ T& xValueT(Coord l_ijk) { return x[l_ijk[0] + halo][l_ijk[1] + halo][l_ijk[2] + halo]; }
	__device__ T& diagValueT(Coord l_ijk) { return diag[l_ijk[0]][l_ijk[1]][l_ijk[2]]; }
	__device__ T& offDiag0ValueT(Coord l_ijk) { return off_diag0[l_ijk[0]][l_ijk[1]][l_ijk[2]]; }
	__device__ T& offDiag1ValueT(Coord l_ijk) { return off_diag1[l_ijk[0]][l_ijk[1]][l_ijk[2]]; }
	__device__ T& offDiag2ValueT(Coord l_ijk) { return off_diag2[l_ijk[0]][l_ijk[1]][l_ijk[2]]; }
    //take the face coeff of the negative direction of actual tile local voxel l_ijk
	__device__ T& offDiagValueT(int axis, Coord l_ijk) {
		if (axis == 0) return off_diag0[l_ijk[0]][l_ijk[1]][l_ijk[2]];
		if (axis == 1) return off_diag1[l_ijk[0]][l_ijk[1]][l_ijk[2]];
        return off_diag2[l_ijk[0]][l_ijk[1]][l_ijk[2]];
	}

    __device__ T negativeLap(Coord l_ijk) {
        //it's DIRICHLET of NEUMANN
        if (diagValueT(l_ijk) == 0) return 0;

        T x0 = xValueT(l_ijk);
		T sum = x0 * diagValueT(l_ijk);

        ////if (l_ijk == Coord(4, 4, 4)) 
        //{
        //    printf("AMG x0 %f diag %f sum %f\n", x0, diagValueT(l_ijk), sum);
        //}

		for (int axis : { 0, 1, 2 }) {
			for (int sgn : { -1, 1 }) {
				Coord nl_ijk = l_ijk;
				nl_ijk[axis] += sgn;
                //the "upwind" cell, with higher axis coord
                Coord ul_ijk = l_ijk;
                ul_ijk[axis] += (sgn == -1) ? 0 : 1;

			    

                sum += offDiagValueT(axis, ul_ijk) * xValueT(nl_ijk);
				//CUDA_ASSERT(isfinite(offDiagValueT(axis, ul_ijk)));
                //CUDA_ASSERT(isfinite(xValueT(nl_ijk)), "xValueT %f nl_ijk %d %d %d", xValueT(nl_ijk), nl_ijk[0], nl_ijk[1], nl_ijk[2]);

                ////if (l_ijk == Coord(4, 4, 4)) 
                //{
                //    T h = 1. / 16;
                //    T induced_u = (xValueT(nl_ijk) - x0) / h;
                //    printf("AMG axis %d sgn %d nl_ijk %d %d %d ul_ijk %d %d %d off %f nx %f induced u %f sum %f\n", axis, sgn, nl_ijk[0], nl_ijk[1], nl_ijk[2], ul_ijk[0], ul_ijk[1], ul_ijk[2], offDiagValueT(axis, ul_ijk), xValueT(nl_ijk), induced_u, sum);
                //}
			}
		}

		return sum;
    }

    __device__ T negativeLapOuterNonLeaf(Coord l_ijk) {
        //this is LEAF, only calculate terms induced by NONLEAF cells
        //it's DIRICHLET of NEUMANN
        if (diagValueT(l_ijk) == 0) return 0;
        T x0 = absttypeT(l_ijk) == NONLEAF ? xValueT(l_ijk) : 0;
        T sum = x0 * diagValueT(l_ijk);
        for (int axis : { 0, 1, 2 }) {
            for (int sgn : { -1, 1 }) {
                Coord nl_ijk = l_ijk;
                nl_ijk[axis] += sgn;
                //the "upwind" cell, with higher axis coord
                Coord ul_ijk = l_ijk;
                ul_ijk[axis] += (sgn == -1) ? 0 : 1;

				T x1 = absttypeT(nl_ijk) == NONLEAF ? xValueT(nl_ijk) : 0;

                sum += offDiagValueT(axis, ul_ijk) * x1;
            }
        }

        return sum;
    }
};

//vi in [0,64)
__device__ static Coord FaceNeighborLocalCoord(int axis, int sgn, const int vi) {
    int axk = (sgn == -1) ? -1 : 8;
    int i = vi / 8, j = vi % 8;
    return axis == 0 ? Coord(axk, i, j) : axis == 1 ? Coord(i, axk, j) : Coord(i, j, axk);
}

//__device__ static Coord FastLocalOffsetToCoord(int vi) {
//    return { vi / 64, (vi / 8) % 8, vi % 8 };
//}

__device__ void LoadAMGLaplacianTileData(const HATileAccessor<Tile>& acc, const HATileInfo<Tile>& info, AMGLaplacianTileData& shared_data, const int x_channel, const int coeff_channel, int ti) {
    constexpr int SN = 10;
    const int shared_offset = 1;

    auto& tile = info.tile();
	auto h = acc.voxelSize(info);

    for (int i = 0; i < 4; i++) {
        // Voxel index
        int vi = i * 128 + ti;
        Coord l_ijk = acc.localOffsetToCoord(vi);

        // Load x, off-diagonal and diagonal coefficients
        shared_data.absttypeT(l_ijk) = info.mType;
        shared_data.xValueT(l_ijk) = tile.type(l_ijk) == INTERIOR ? tile(x_channel, vi) : 0;
        shared_data.offDiag0ValueT(l_ijk) = tile(coeff_channel, vi);
        shared_data.offDiag1ValueT(l_ijk) = tile(coeff_channel + 1, vi);
        shared_data.offDiag2ValueT(l_ijk) = tile(coeff_channel + 2, vi);

        shared_data.diagValueT(l_ijk) = tile(coeff_channel + 3, vi);  // Load diagonal coefficient

  //      CUDA_ASSERT(isfinite(shared_data.xValueT(l_ijk)));
		//CUDA_ASSERT(isfinite(shared_data.offDiag0ValueT(l_ijk)));
		//CUDA_ASSERT(isfinite(shared_data.offDiag1ValueT(l_ijk)));
		//CUDA_ASSERT(isfinite(shared_data.offDiag2ValueT(l_ijk)));
		//CUDA_ASSERT(isfinite(shared_data.diagValueT(l_ijk)));
    }

    __syncthreads();


    Coord b_ijk = info.mTileCoord;

    //we use [0, 64) for negative boundaries and [64, 128) for positive boundaries
    int fi, sgn;
    if (ti < 64) {
        fi = ti;
        sgn = -1;
    }
    else {
        fi = ti - 64;
        sgn = 1;
    }

    for (int axis : {0, 1, 2}) {
        Coord fl_ijk = FaceNeighborLocalCoord(axis, sgn, fi);
        //for example, for positive boundary, fl_ijk may be (8,j,k), and the cell inside the center tile is (7,j,k)
        Coord cl_ijk = fl_ijk; cl_ijk[axis] -= sgn;
        T avg_x = 0;
        Coord cl1_ijk = cl_ijk;
        for (int di : {0, 1}) {
            cl1_ijk[0] = (cl_ijk[0] ^ di);
            for (int dj : {0, 1}) {
				cl1_ijk[1] = (cl_ijk[1] ^ dj);
                for (int dk : {0, 1}) {
					cl1_ijk[2] = (cl_ijk[2] ^ dk);
					avg_x += shared_data.xValueT(cl1_ijk);
                }
            }
        }
		avg_x /= 8;

        Coord nb_ijk = b_ijk; nb_ijk[axis] += sgn;
        //for sgn==-1 (load negative boundaries), the local coord in the neighboring tile is 7
        //for sgn==1 (load positive boundaries), the local coord in the neighboring tile is 0
        Coord nl_ijk = fl_ijk; nl_ijk[axis] = (sgn == -1) ? 7 : 0;

        //HATileInfo<Tile> ninfo = acc.tileInfo(info.mLevel, nb_ijk);
        HATileInfo<Tile> ninfo = (sgn == -1) ? tile.mNeighbors[axis] : tile.mNeighbors[axis + 3];

        if (ninfo.empty()) {
            shared_data.absttypeT(fl_ijk) = info.mType;
            shared_data.xValueT(fl_ijk) = 0;
            if (sgn == 1) shared_data.offDiagValueT(axis, fl_ijk) = h;
        }
        else if (ninfo.mType & GHOST) {
            shared_data.absttypeT(fl_ijk) = ninfo.mType;
            //dp/dx calculated with coarse grid equals to fine grid
            auto& ntile = ninfo.tile();
            {
                T V1 = ntile(x_channel, nl_ijk);
                T V0 = avg_x;

                //Coord clc_ijk = cl_ijk; clc_ijk[0] ^= 1; clc_ijk[1] ^= 1; clc_ijk[2] ^= 1;
                //T V0 = (shared_data.xValueT(cl_ijk) + shared_data.xValueT(clc_ijk)) / 2;

                T vg = shared_data.xValueT(cl_ijk) + 0.5 * (V1 - V0);
                //T vg = shared_data.xValueT(cl_ijk) +  (V1 - V0);
                shared_data.xValueT(fl_ijk) = vg;

                {
                    auto ng_ijk = acc.localToGlobalCoord(ninfo, nl_ijk);
                    CUDA_ASSERT(isfinite(V1), "bad V1 value %f with axis %d sgn %d level %d ng_ijk %d %d %d ntiletype %d nb_ijk %d %d %d nl_ijk %d %d %d", V1, axis, sgn, ninfo.mLevel, ng_ijk[0], ng_ijk[1], ng_ijk[2], ninfo.mType, nb_ijk[0], nb_ijk[1], nb_ijk[2], nl_ijk[0], nl_ijk[1], nl_ijk[2]);
                }

                if (sgn == 1) shared_data.offDiagValueT(axis, fl_ijk) = ninfo.tile()(coeff_channel + axis, nl_ijk);
            }

            //{
            //    T vH = ninfo.tile()(x_channel, nl_ijk);//larger cell center, which is a corner of the ghost cell

            //    //next we e0xtrapolate the opposite corner of the ghost cell
            //    //Afivo: a framework for quadtree/octree AMR with shared-memory parallelization and geometric multigrid methods

            //    //for example, for positive boundary, fl_ijk may be (8,j,k), and the cell inside the center tile is (7,j,k)
            //    Coord cl_ijk = fl_ijk; cl_ijk[axis] -= sgn;
            //    T vh = shared_data.xValueT(cl_ijk);
            //    Coord cl0_ijk = cl_ijk; cl0_ijk[0] ^= 1; T vh0 = shared_data.xValueT(cl0_ijk);
            //    Coord cl1_ijk = cl_ijk; cl1_ijk[1] ^= 1; T vh1 = shared_data.xValueT(cl1_ijk);
            //    Coord cl2_ijk = cl_ijk; cl2_ijk[2] ^= 1; T vh2 = shared_data.xValueT(cl2_ijk);
            //    //vh - 0.5 * (vh0 - vh) - 0.5 * (vh1 - vh) - 0.5 * (vh2 - vh);
            //    T v1 = 2.5 * vh - 0.5 * (vh0 + vh1 + vh2);

            //    shared_data.xValueT(fl_ijk) = (vH + v1) / 2;
            //    if (sgn == 1) shared_data.offDiagValueT(axis, fl_ijk) = ninfo.tile()(coeff_channel + axis, nl_ijk);
            //}
        }
        else {
			shared_data.absttypeT(fl_ijk) = ninfo.mType;
			auto& ntile = ninfo.tile();
            shared_data.xValueT(fl_ijk) = (ntile.type(nl_ijk) == INTERIOR ? ntile(x_channel, nl_ijk) : 0);
            if (sgn == 1) shared_data.offDiagValueT(axis, fl_ijk) = ninfo.tile()(coeff_channel + axis, nl_ijk);
        }
    }
}

__global__ void NegativeLaplacianSameLevelAMG128Kernel(const HATileAccessor<Tile> acc, HATileInfo<Tile>* tiles, int subtree_level, uint8_t launch_tile_types, int x_channel, int coeff_channel, int Ax_channel) {             
    __shared__ AMGLaplacianTileData shared_data;

    //block idx (tile idx), distinguish from thread idx
    int bi = blockIdx.x;
    //thread idx
    int ti = threadIdx.x;

    //somehow it's faster with the reference symbol
    const auto& info = tiles[bi];

    if (!(info.subtreeType(subtree_level) & launch_tile_types)) return;

    LoadAMGLaplacianTileData(acc, info, shared_data, x_channel, coeff_channel, ti);
    __syncthreads();


    for (int i = 0; i < 4; i++) {
        //voxel idx
        int vi = i * 128 + ti;
		Coord l_ijk = acc.localOffsetToCoord(vi);

		//auto g_ijk = acc.composeGlobalCoord(info.mTileCoord, l_ijk);
  //      if (info.mLevel==1&&g_ijk == Coord(7,8,10)) {
  //          printf("l_ijk: %d %d %d\n", l_ijk[0], l_ijk[1], l_ijk[2]);
  //      }
  //      else continue;

        info.tile()(Ax_channel, vi) = info.tile().type(vi) == INTERIOR ? shared_data.negativeLap(l_ijk) : 0;

        {
			auto g_ijk = acc.composeGlobalCoord(info.mTileCoord, l_ijk);
            CUDA_ASSERT(isfinite(info.tile()(Ax_channel, vi)), "invalid laplacian value %f at level %d g_ijk %d %d %d cell type %d", info.tile()(Ax_channel, vi), info.mLevel, g_ijk[0], g_ijk[1], g_ijk[2], info.tile().type(vi));
        }
    }
}

void NegativeLaplacianSameLevelAMG128(HADeviceGrid<Tile>& grid, thrust::device_vector<HATileInfo<Tile>>& tiles, int launch_tile_num, int subtree_level, uint8_t launch_tile_types, int x_channel, int coeff_channel, int Ax_channel) {
    if (launch_tile_num > 0) {
        NegativeLaplacianSameLevelAMG128Kernel << <launch_tile_num, 128 >> > (grid.deviceAccessor(), thrust::raw_pointer_cast(tiles.data()), subtree_level, launch_tile_types, x_channel, coeff_channel, Ax_channel);
    }
}

//on all leafs of the tree
void AMGFullNegativeLaplacianOnLeafs(HADeviceGrid<Tile>& grid, const int x_channel, const int coeff_channel, const int Ax_channel) {
    //if (true) {
    //    Info("before accumulation");
    //    //show velocity on polyscope before proj
    //    polyscope::init();
    //    polyscope::removeAllStructures();
    //    auto holder = grid.getHostTileHolder(LEAF | NONLEAF | GHOST);
    //    IOFunc::AddLeveledPoissonGridCellCentersToPolyscopePointCloud(holder,
    //        { { -1,"type" }, { x_channel, "x_channel"} },
    //        {  }, -1, 1e10
    //    );
    //    //IOFunc::AddLeveledPoissonGridCellCentersToPolyscopePointCloud(holder, { { -1,"type" }, { BufChnls::vor, "vorticity" } }, { { BufChnls::u, "velocity" } });
    //    polyscope::show();
    //}

	//Info("before accumulation leaf dot: {}", Dot(grid, x_channel, x_channel, LEAF));

    PropagateToChildren(grid, x_channel, x_channel, -1, GHOST, LAUNCH_SUBTREE, INTERIOR | DIRICHLET | NEUMANN);
    AccumulateToParentsOneStep(grid, x_channel, x_channel, LEAF, 1. / 8, false, INTERIOR | DIRICHLET | NEUMANN);

    //if (true) {
    //    cudaDeviceSynchronize();
    //    //show velocity on polyscope before proj
    //    polyscope::init();
    //    polyscope::removeAllStructures();
    //    auto holder = grid.getHostTileHolder(LEAF | NONLEAF | GHOST);
    //    IOFunc::AddLeveledPoissonGridCellCentersToPolyscopePointCloud(holder,
    //        { { -1,"type" }, { x_channel, "x_channel"} },
    //        {  }, -1, 1e10
    //    );
    //    //IOFunc::AddLeveledPoissonGridCellCentersToPolyscopePointCloud(holder, { { -1,"type" }, { BufChnls::vor, "vorticity" } }, { { BufChnls::u, "velocity" } });
    //    polyscope::show();
    //}

    //SanityCheckChannelCellValues(grid, x_channel, LEAF | GHOST);

    //Info("after accumulation leaf dot: {}", Dot(grid, x_channel, x_channel, LEAF));





    NegativeLaplacianSameLevelAMG128(grid, grid.dAllTiles, grid.dAllTiles.size(), -1, LEAF, x_channel, coeff_channel, Ax_channel);
}

__global__ void AMGAddGradientToFace128Kernel(const HATileAccessor<Tile> acc, HATileInfo<Tile>* tiles, int subtree_level, uint8_t launch_tile_types, int x_channel, int coeff_channel, int u_channel) {
    __shared__ AMGLaplacianTileData shared_data;
    //bi: block idx, ti: thread idx
    int bi = blockIdx.x, ti = threadIdx.x;
    //somehow it's faster with the reference symbol
    const auto& info = tiles[bi];
    if (!(info.subtreeType(subtree_level) & launch_tile_types)) return;
    LoadAMGLaplacianTileData(acc, info, shared_data, x_channel, coeff_channel, ti);
    __syncthreads();

    auto& tile = info.tile();
	auto h = acc.voxelSize(info);
    for (int i = 0; i < 4; i++) {
        //voxel idx
        int vi = i * 128 + ti;
        Coord l_ijk = acc.localOffsetToCoord(vi);

        

        for (int axis : {0, 1, 2}) {
			//printf("axis %d l_ijk %d %d %d u %f\n",axis, l_ijk[0], l_ijk[1], l_ijk[2], tile(u_channel + axis, l_ijk));

            Coord dl_ijk = l_ijk; dl_ijk[axis]--;
			T pu = shared_data.xValueT(l_ijk);
			T pd = shared_data.xValueT(dl_ijk);
            //tile(u_channel + axis, l_ijk) -= (pu - pd) * shared_data.offDiagValueT(axis, l_ijk) / (h * h);
            
			auto fluid_ratio = -shared_data.offDiagValueT(axis, l_ijk) / h;
            if (fluid_ratio > 0) {
                tile(u_channel + axis, l_ijk) += (pu - pd) / h;
            }

    //        {
				//auto g_ijk = acc.composeGlobalCoord(info.mTileCoord, l_ijk);
    //            if (
    //                //(info.mLevel==2&&g_ijk == Coord(16,30,22))
    //                //||
    //                (info.mLevel==1&&g_ijk==Coord(7,8,10))
    //                ) {
				//	printf("calculating grad g_ijk %d %d %d axis %d pu %f pd %f off %f term %f vel %f\n", g_ijk[0], g_ijk[1], g_ijk[2], axis, pu, pd, shared_data.offDiagValueT(axis, l_ijk), (pu - pd) / h, tile(u_channel + axis, l_ijk));
    //            }
    //        }
        }
    }
}

void AMGAddGradientToFace(HADeviceGrid<Tile>& grid, int subtree_level, uint8_t launch_tile_types, int x_channel, int coeff_channel, int u_channel) {
    //will ignore faces with that fluid ratio is 0

    //first calculate GHOST and NONLEAF values
    PropagateToChildren(grid, x_channel, x_channel, -1, GHOST, LAUNCH_SUBTREE, INTERIOR | DIRICHLET | NEUMANN);
    AccumulateToParentsOneStep(grid, x_channel, x_channel, LEAF, 1. / 8, false, INTERIOR | DIRICHLET | NEUMANN);
    //then launch AMGAddGradientToFace128Kernel on all leafs to add grad(x) to u
    AMGAddGradientToFace128Kernel << <grid.dAllTiles.size(), 128 >> > (grid.deviceAccessor(), thrust::raw_pointer_cast(grid.dAllTiles.data()), subtree_level, launch_tile_types, x_channel, coeff_channel, u_channel);
}

__global__ void AMGAddFaceWeightedGradientToFace128Kernel(const HATileAccessor<Tile> acc, HATileInfo<Tile>* tiles, int subtree_level, uint8_t launch_tile_types, int x_channel, int coeff_channel, int u_channel) {
    __shared__ AMGLaplacianTileData shared_data;
    //bi: block idx, ti: thread idx
    int bi = blockIdx.x, ti = threadIdx.x;
    //somehow it's faster with the reference symbol
    const auto& info = tiles[bi];
    if (!(info.subtreeType(subtree_level) & launch_tile_types)) return;
    LoadAMGLaplacianTileData(acc, info, shared_data, x_channel, coeff_channel, ti);
    __syncthreads();

    auto& tile = info.tile();
    auto h = acc.voxelSize(info);
    for (int i = 0; i < 4; i++) {
        //voxel idx
        int vi = i * 128 + ti;
        Coord l_ijk = acc.localOffsetToCoord(vi);



        for (int axis : {0, 1, 2}) {
            //printf("axis %d l_ijk %d %d %d u %f\n",axis, l_ijk[0], l_ijk[1], l_ijk[2], tile(u_channel + axis, l_ijk));

            Coord dl_ijk = l_ijk; dl_ijk[axis]--;
            T pu = shared_data.xValueT(l_ijk);
            T pd = shared_data.xValueT(dl_ijk);
            //tile(u_channel + axis, l_ijk) -= (pu - pd) * shared_data.offDiagValueT(axis, l_ijk) / (h * h);
            //tile(u_channel + axis, l_ijk) += (pu - pd) / h;
            auto fluid_ratio = -shared_data.offDiagValueT(axis, l_ijk) / h;
            tile(u_channel + axis, l_ijk) += (pu - pd) / h * fluid_ratio;

            //{
            //    auto g_ijk = acc.localToGlobalCoord(info, l_ijk);
            //    if (g_ijk == Coord(3, 4, 2)) {
            //        printf("AMGAddFaceWeightedGradientToFace128Kernel g_ijk %d %d %d axis %d pu %f pd %f fluid_ratio %f\n", g_ijk[0], g_ijk[1], g_ijk[2], pu, pd, fluid_ratio);
            //    }
            //}

            //        {
                        //auto g_ijk = acc.composeGlobalCoord(info.mTileCoord, l_ijk);
            //            if (
            //                //(info.mLevel==2&&g_ijk == Coord(16,30,22))
            //                //||
            //                (info.mLevel==1&&g_ijk==Coord(7,8,10))
            //                ) {
                        //	printf("calculating grad g_ijk %d %d %d axis %d pu %f pd %f off %f term %f vel %f\n", g_ijk[0], g_ijk[1], g_ijk[2], axis, pu, pd, shared_data.offDiagValueT(axis, l_ijk), (pu - pd) / h, tile(u_channel + axis, l_ijk));
            //            }
            //        }
        }
    }
}

void AMGAddFaceWeightedGradientToFace(HADeviceGrid<Tile>& grid, int subtree_level, uint8_t launch_tile_types, int x_channel, int coeff_channel, int u_channel) {
    //first calculate GHOST and NONLEAF values
    PropagateToChildren(grid, x_channel, x_channel, -1, GHOST, LAUNCH_SUBTREE, INTERIOR | DIRICHLET | NEUMANN);
    AccumulateToParentsOneStep(grid, x_channel, x_channel, LEAF, 1. / 8, false, INTERIOR | DIRICHLET | NEUMANN);
    //then launch AMGAddGradientToFace128Kernel on all leafs to add grad(x) to u
    AMGAddFaceWeightedGradientToFace128Kernel << <grid.dAllTiles.size(), 128 >> > (grid.deviceAccessor(), thrust::raw_pointer_cast(grid.dAllTiles.data()), subtree_level, launch_tile_types, x_channel, coeff_channel, u_channel);
}


void AMGVolumeWeightedDivergenceWithoutCoeffOnLeafs(HADeviceGrid<Tile>& grid, int u_channel, int x_channel) {
    for (int axis : {0, 1, 2}) {
        PropagateToChildren(grid, u_channel + axis, u_channel + axis, -1, GHOST, LAUNCH_SUBTREE, INTERIOR | DIRICHLET | NEUMANN);
        //AccumulateToParentsOneStep(grid, u_channel + axis, u_channel + axis, LEAF, 1. / 8, false, INTERIOR | DIRICHLET | NEUMANN);
    }
    AccumulateFacesToParentsOneStep(grid, u_channel, u_channel, LEAF, 1. / 4, false, INTERIOR | DIRICHLET | NEUMANN);
    grid.launchVoxelFuncOnAllTiles(
        [=] __device__(HATileAccessor<Tile>&acc, HATileInfo<Tile>&info, const Coord & l_ijk) {
        auto h = acc.voxelSize(info);
        Tile& tile = info.tile();
        uint8_t ctype0 = tile.type(l_ijk);
        T sum = 0;

        //iterate neighbors
        acc.iterateSameLevelNeighborVoxels(info, l_ijk,
            [&]__device__(const HATileInfo<Tile>&ninfo, const Coord & nl_ijk, const int axis, const int sgn) {

            T u0 = tile(u_channel + axis, l_ijk);
            T u1;
            //CUDA_ASSERT(isfinite(u0), "u0 %f is not finite at level %d l_ijk %d %d %d axis %d sgn %d\n", u0, info.mLevel, l_ijk[0], l_ijk[1], l_ijk[2], axis, sgn);

            if (ninfo.empty()) {
                u1 = 0;
            }
            else {
                auto& ntile = ninfo.tile();
                u1 = ntile(u_channel + axis, nl_ijk);
            }
			//CUDA_ASSERT(isfinite(u1), "u1 %f is not finite at level %d nl_ijk %d %d %d axis %d sgn %d\n", u1, info.mLevel, nl_ijk[0], nl_ijk[1], nl_ijk[2], axis, sgn);

            sum += (sgn == -1) ? -u0 * h * h : u1 * h * h;
			
        });

        //tile(x_channel, l_ijk) = sum;
        tile(x_channel, l_ijk) = (ctype0 & INTERIOR) ? sum : 0;

    }, LEAF);
}

void AMGVolumeWeightedDivergenceOnLeafs(HADeviceGrid<Tile>& grid, int u_channel, int coeff_channel, int x_channel) {
    for (int axis : {0, 1, 2}) {
        PropagateToChildren(grid, u_channel + axis, u_channel + axis, -1, GHOST, LAUNCH_SUBTREE, INTERIOR | DIRICHLET | NEUMANN);
        //AccumulateToParentsOneStep(grid, u_channel + axis, u_channel + axis, LEAF, 1. / 8, false, INTERIOR | DIRICHLET | NEUMANN);
    }
    AccumulateFacesToParentsOneStep(grid, u_channel, u_channel, LEAF, 1. / 4, false, INTERIOR | DIRICHLET | NEUMANN);

    grid.launchVoxelFuncOnAllTiles(
        [=] __device__(HATileAccessor<Tile>&acc, HATileInfo<Tile>&info, const Coord & l_ijk) {
        auto h = acc.voxelSize(info);
        Tile& tile = info.tile();
        uint8_t ctype0 = tile.type(l_ijk);
        T sum = 0;

        //iterate neighbors
        acc.iterateSameLevelNeighborVoxels(info, l_ijk,
            [&]__device__(const HATileInfo<Tile>&ninfo, const Coord & nl_ijk, const int axis, const int sgn) {

            T coeff0 = tile(coeff_channel + axis, l_ijk);
            T u0 = tile(u_channel + axis, l_ijk);
            T coeff1;
            T u1;

            if (ninfo.empty()) {
                u1 = 0;
                coeff1 = 0;
            }
            else {
                auto& ntile = ninfo.tile();
                u1 = ntile(u_channel + axis, nl_ijk);
                coeff1 = ntile(coeff_channel + axis, nl_ijk);
            }
            T coeff = (sgn == -1) ? coeff0 : coeff1;

            //basically coeff is -h
            sum += (sgn == -1) ? u0 * coeff * h : -u1 * coeff * h;

            //sum += (sgn == -1) ? -u0 * h * h : u1 * h * h;

        });

        //tile(x_channel, l_ijk) = sum;
        tile(x_channel, l_ijk) = (ctype0 & INTERIOR) ? sum : 0;

    }, LEAF);
}

//for single level smoothing, does not consider ttype
__global__ void NegativeLaplacianAndGaussSeidelSameLevelAMG128Kernel(const HATileAccessor<Tile> acc, HATileInfo<Tile>* tiles, int subtree_level, uint8_t launch_tile_types, int x_channel, int coeff_channel, int rhs_channel, int color, const double omega) {
    __shared__ AMGLaplacianTileData shared_data;


    //block idx (tile idx), distinguish from thread idx
    int bi = blockIdx.x;
    //thread idx
    int ti = threadIdx.x;

    //somehow it's faster with the reference symbol
    const auto& info = tiles[bi];


    if (!(info.subtreeType(subtree_level) & launch_tile_types)) return;

    LoadAMGLaplacianTileData(acc, info, shared_data, x_channel, coeff_channel, ti);

    __syncthreads();


    for (int i = 0; i < 4; i++) {
        //voxel idx
        int vi = i * 128 + ti;
        Coord l_ijk = acc.localOffsetToCoord(vi);
		int li = l_ijk[0], lj = l_ijk[1], lk = l_ijk[2];
        if ((li + lj + lk) % 2 == color) {
            uint8_t ctype = info.tile().type(vi);
            T b = info.tile()(rhs_channel, vi);
            T Ax = shared_data.negativeLap(l_ijk);
			T D = shared_data.diagValueT(l_ijk);
            if (D == 0 && (ctype & INTERIOR)) {
                auto g_ijk = acc.localToGlobalCoord(info, l_ijk);
				CUDA_ASSERT(false, "D is zero at level %d g_ijk %d %d %d\n", info.mLevel, g_ijk[0], g_ijk[1], g_ijk[2]);
            }
            T delta_x = (ctype & INTERIOR) ? (b - Ax) / D : 0;
			CUDA_ASSERT(isfinite(delta_x), "delta_x is not finite at level %d tile coord %d %d %d l_ijk %d %d %d\n", info.mLevel, info.mTileCoord[0], info.mTileCoord[1], info.mTileCoord[2], l_ijk[0], l_ijk[1], l_ijk[2]);
            info.tile()(x_channel, vi) = shared_data.xValueT(l_ijk) + delta_x * omega;
        }
    }
}

void NegativeLaplacianAndGaussSeidelSameLevelAMG128(HADeviceGrid<Tile>& grid, thrust::device_vector<HATileInfo<Tile>>& tiles, int launch_tile_num, int subtree_level, uint8_t launch_tile_types, int x_channel, int coeff_channel, int rhs_channel, int color, const double omega) {
    if (launch_tile_num > 0) {
        NegativeLaplacianAndGaussSeidelSameLevelAMG128Kernel << <launch_tile_num, 128 >> > (grid.deviceAccessor(), thrust::raw_pointer_cast(tiles.data()), subtree_level, launch_tile_types, x_channel, coeff_channel, rhs_channel, color, omega);
    }
}



void GaussSeidelAMG(int iters, int order, HADeviceGrid<Tile>& grid, const int level, const int x_channel, const int coeff_channel, const int rhs_channel, const double omega) {
    //order==0: 0,1
    //order==1: 1,0
    for (int i = 0; i < iters; i++) {
        NegativeLaplacianAndGaussSeidelSameLevelAMG128(grid, grid.dTileArrays[level], grid.hNumTiles[level], level, LEAF, x_channel, coeff_channel, rhs_channel, order, omega);
        NegativeLaplacianAndGaussSeidelSameLevelAMG128(grid, grid.dTileArrays[level], grid.hNumTiles[level], level, LEAF, x_channel, coeff_channel, rhs_channel, 1 - order, omega);
    }
}

__global__ void ResidualAndRestrictAMG128Kernel(HATileAccessor<Tile> acc, HATileInfo<Tile>* fine_tiles, int level, uint8_t launch_tile_types, int fine_x_channel, int fine_coeff_channel, int fine_rhs_channel, int coarse_x_channel, int coarse_residual_channel, T residual_op_coeff) {
    __shared__ AMGLaplacianTileData shared_data;
    __shared__ T residual[8 * 8 * 8];
    //block idx (tile idx), distinguish from thread idx
    int bi = blockIdx.x;
    //thread idx
    int ti = threadIdx.x;

    auto& finfo = fine_tiles[bi];


    if (!(finfo.subtreeType(level) & launch_tile_types)) return;
    auto h = acc.voxelSize(finfo);

    LoadAMGLaplacianTileData(acc, finfo, shared_data, fine_x_channel, fine_coeff_channel, ti);
    __syncthreads();

    //calculate residual
    for (int i = 0; i < 4; i++) {
        //voxel idx
        int vi = i * 128 + ti;
        Coord l_ijk = acc.localOffsetToCoord(vi);
        residual[vi] = finfo.tile()(fine_rhs_channel, vi) - shared_data.negativeLap(l_ijk);
        //finfo.tile()(coarse_residual_channel, vi) = residual[vi];
    }

    __syncthreads();

    if (ti < 64) {
        Coord fl_ijk(ti / 16 * 2, (ti / 4) % 4 * 2, ti % 4 * 2);
        Coord fg_ijk = acc.localToGlobalCoord(finfo, fl_ijk);
        Coord cg_ijk = acc.parentCoord(fg_ijk);
        HATileInfo<Tile> cinfo; Coord cl_ijk;//coarse tile and local coord
        acc.findVoxel(level - 1, cg_ijk, cinfo, cl_ijk);
        if (!cinfo.empty()) {
            T residual_sum = 0;
            T x_sum = 0;
            for (int ii : {0, 1}) {
                for (int jj : {0, 1}) {
                    for (int kk : {0, 1}) {
                        Coord fl1_ijk = fl_ijk + Coord(ii, jj, kk);
                        int vi1 = acc.localCoordToOffset(fl1_ijk);
                        residual_sum += residual[vi1];
                        x_sum += shared_data.xValueT(fl1_ijk);
                    }
                }
            }
            //ghost accumulate
            if (finfo.subtreeType(level) & GHOST) {
                //auto& ctile = cinfo.tile();
                //ctile(coarse_residual_channel, cl_ijk) += sum;
     //           {
					//printf("cg_ijk %d %d %d sum %f\n", cg_ijk[0], cg_ijk[1], cg_ijk[2], sum);
     //           }
            }
            else {
                auto& ctile = cinfo.tile();
                ctile(coarse_residual_channel, cl_ijk) = residual_sum * residual_op_coeff;
                //ctile(coarse_x_channel, cl_ijk) = 0;
                ctile(coarse_x_channel, cl_ijk) = x_sum / 8;
            }
        }

    }
}

void ResidualAndRestrictAMG(HADeviceGrid<Tile>& grid, int fine_x_channel, int fine_coeff_channel, int fine_rhs_channel, int coarse_x_channel, int coarse_residual_channel, int level, uint8_t launch_tile_types, T residual_op_coeff) {
    ResidualAndRestrictAMG128Kernel << <grid.hNumTiles[level], 128 >> > (grid.deviceAccessor(), thrust::raw_pointer_cast(grid.dTileArrays[level].data()), level, launch_tile_types, fine_x_channel, fine_coeff_channel, fine_rhs_channel, coarse_x_channel, coarse_residual_channel, residual_op_coeff);
}

__global__ void DeductFluxOnAbsLeafs128Kernel(HATileAccessor<Tile> acc, HATileInfo<Tile>* tiles, int x_channel, int coeff_channel, int f_channel, int rhs_channel) {
    __shared__ AMGLaplacianTileData shared_data;
    //block idx (tile idx), distinguish from thread idx
    int bi = blockIdx.x;
    //thread idx
    int ti = threadIdx.x;

    auto& info = tiles[bi];
    auto& tile = info.tile();


    if (!(info.mType & LEAF)) return;

    LoadAMGLaplacianTileData(acc, info, shared_data, x_channel, coeff_channel, ti);
    __syncthreads();

    //calculate residual
    for (int i = 0; i < 4; i++) {
        //voxel idx
        int vi = i * 128 + ti;
        Coord l_ijk = acc.localOffsetToCoord(vi);

		//tile(rhs_channel, l_ijk) -= shared_data.negativeLap(l_ijk);
        if (tile.type(l_ijk) & INTERIOR) tile(rhs_channel, l_ijk) = tile(f_channel, l_ijk) - shared_data.negativeLapOuterNonLeaf(l_ijk);
        else tile(rhs_channel, l_ijk) = 0;
    }
}

void DeductFluxOnAbsLeafs(HADeviceGrid<Tile>& grid, int level, int x_channel, int coeff_channel, int f_channel, int rhs_channel) {
    DeductFluxOnAbsLeafs128Kernel << <grid.hNumTiles[level], 128 >> > (
        grid.deviceAccessor(), thrust::raw_pointer_cast(grid.dTileArrays[level].data()),
        x_channel, coeff_channel, f_channel, rhs_channel
        );
}

__global__ void SetLevelZeroAbsTiles128Kernel(HATileAccessor<Tile> acc, HATileInfo<Tile>* tiles, int level, uint8_t abs_tile_types, int x_channel) {
    //block idx (tile idx), distinguish from thread idx
    int bi = blockIdx.x;
    //thread idx
    int ti = threadIdx.x;

    auto& info = tiles[bi];
    auto& tile = info.tile();
    if (!(info.mType & abs_tile_types)) return;

	for (int i = 0; i < 4; i++) {
		int vi = i * 128 + ti;
        Coord l_ijk = acc.localOffsetToCoord(vi);
		tile(x_channel, l_ijk) = 0;
	}
}

void SetLevelZeroAbsTiles(HADeviceGrid<Tile>& grid, int level, uint8_t abs_tile_types, int x_channel) {
	SetLevelZeroAbsTiles128Kernel << <grid.hNumTiles[level], 128 >> > (grid.deviceAccessor(), thrust::raw_pointer_cast(grid.dTileArrays[level].data()), level, abs_tile_types, x_channel);
}

__global__ void ProlongateAndUpdateAMG128Kernel(HATileAccessor<Tile> acc, HATileInfo<Tile>* fine_tiles, int fine_level, uint8_t fine_tile_types, int coarse_x_channel, int fine_x_channel, T prolong_coeff) {
    //block idx (tile idx), distinguish from thread idx
    int bi = blockIdx.x;
    //thread idx
    int ti = threadIdx.x;

    auto& finfo = fine_tiles[bi];
    auto fttype = finfo.subtreeType(fine_level);
    if (!(fttype & fine_tile_types)) return;

    for (int i = 0; i < 4; i++) {
        int fvi = i * 128 + ti;
        Coord fl_ijk = acc.localOffsetToCoord(fvi);
        Coord fg_ijk = acc.localToGlobalCoord(finfo, fl_ijk);
        auto fctype = finfo.tile().type(fvi);

        Coord cg_ijk = acc.parentCoord(fg_ijk);
        HATileInfo<Tile> cinfo; Coord cl_ijk;//coarse tile and local coord
        acc.findVoxel(fine_level - 1, cg_ijk, cinfo, cl_ijk);

        T cx = (cinfo.empty()) ? 0 : cinfo.tile()(coarse_x_channel, cl_ijk);
        //T cx = (cinfo.empty()) ? 0 : cinfo.tile().interiorValue(coarse_x_channel, cl_ijk);
        T fx = finfo.tile()(fine_x_channel, fvi);

        if (fttype & GHOST) {
            finfo.tile()(fine_x_channel, fvi) = (fctype & INTERIOR) ? cx : 0;
        }
        else {
            finfo.tile()(fine_x_channel, fvi) = (fctype & INTERIOR) ? fx + prolong_coeff * cx : 0;
        }
    }
}

void ProlongateAndUpdateAMG128(HADeviceGrid<Tile>& grid, int coarse_x_channel, int fine_x_channel, int fine_level, T prolong_coeff) {
    ProlongateAndUpdateAMG128Kernel << <grid.hNumTiles[fine_level], 128 >> > (grid.deviceAccessor(), thrust::raw_pointer_cast(grid.dTileArrays[fine_level].data()), fine_level, LEAF | GHOST, coarse_x_channel, fine_x_channel, prolong_coeff);
}

//must initialize to zero 
void AMGSolver::VCycle(HADeviceGrid<Tile>& grid, const int x_channel, const int f_channel, const int rhs_channel, const int coeff_channel, int level_iters, int coarsest_iters) {
    //f channel remains unchanged during MG (it will be used in CG iterations)
    //rhs channel is b in SPGrid paper
    grid.launchVoxelFuncOnAllTiles(
        [=]__device__(HATileAccessor<Tile>&acc, HATileInfo<Tile>&info, const Coord & l_ijk) {
        auto& tile = info.tile();
        int vi = acc.localCoordToOffset(l_ijk);
        //initial guess is 0 for LEAF | NONLEAF | GHOST cells
        tile(x_channel, vi) = 0;

        if (info.mType & GHOST) {
            //rhs_channel is 0 for GHOST cells
            tile(rhs_channel, vi) = 0;
        }
        else {
            //rhs_channel is b for LEAF | NONLEAF cells
            tile(rhs_channel, vi) = tile(f_channel, vi);
        }
    },
        LEAF | NONLEAF | GHOST, 4
    );

    //downstroke
    for (int i = grid.mMaxLevel; i > 0; i--) {
        //Info("downstroke level {}", i);
        //{
        //    Info("downstroke level {}", i);
        //    auto holder = grid.getHostTileHolder(LEAF | NONLEAF);
        //    polyscope::init();
        //    IOFunc::AddLeveledPoissonGridCellCentersToPolyscopePointCloud(holder,
        //        {
        //        {-1,"type"} , {x_channel,"x"}, {rhs_channel,"rhs"}, { coeff_channel + 3,"diag" }
        //        },
        //        {}, i, FLT_MAX);
        //    polyscope::show();
        //    polyscope::removeAllStructures();
        //}

        //u^l=0
        //fjinest level already done at the beginning
        GaussSeidelAMG(level_iters, 0, grid, i, x_channel, coeff_channel, rhs_channel, omega);




        //calculate residual and restrict to next level
        //r^l = b^l-Au^l
        ResidualAndRestrictAMG(grid, x_channel, coeff_channel, rhs_channel, x_channel, rhs_channel, i, LEAF, R_restrict_coeff);


    }


     
	GaussSeidelAMG(coarsest_iters / 2, 0, grid, 0, x_channel, coeff_channel, rhs_channel, omega);
	GaussSeidelAMG(coarsest_iters / 2, 1, grid, 0, x_channel, coeff_channel, rhs_channel, omega);



    for (int i = 1; i <= grid.mMaxLevel; i++) {
        ProlongateAndUpdateAMG128(grid, x_channel, x_channel, i, prolong_coeff);


        //smoothing: fine.x = smooth(fine.b)
		GaussSeidelAMG(level_iters, 1, grid, i, x_channel, coeff_channel, rhs_channel, omega);
    }

    // timer.stop("upstroke");
}

void AMGSolver::muCycleStep(int current_level, int repeat_times, HADeviceGrid<Tile>& grid, const int x_channel, const int f_channel, const int rhs_channel, const int coeff_channel, int level_iters, int coarsest_iters) {
    if (current_level == 0) {
        GaussSeidelAMG(coarsest_iters / 2, 0, grid, 0, x_channel, coeff_channel, rhs_channel, omega);
        GaussSeidelAMG(coarsest_iters / 2, 1, grid, 0, x_channel, coeff_channel, rhs_channel, omega);
        return;
    }
    
    GaussSeidelAMG(level_iters, 0, grid, current_level, x_channel, coeff_channel, rhs_channel, omega);
    //will set initial guess of coarser level to 0
    ResidualAndRestrictAMG(grid, x_channel, coeff_channel, rhs_channel, x_channel, rhs_channel, current_level, LEAF, R_restrict_coeff);
    DeductFluxOnAbsLeafs(grid, current_level - 1, x_channel, coeff_channel, f_channel, rhs_channel);
    SetLevelZeroAbsTiles(grid, current_level - 1, NONLEAF, x_channel);

    for (int i = 0; i < repeat_times; i++) {
        muCycleStep(current_level - 1, repeat_times, grid, x_channel, f_channel, rhs_channel, coeff_channel, level_iters, coarsest_iters);
    }

	ProlongateAndUpdateAMG128(grid, x_channel, x_channel, current_level, prolong_coeff);
	GaussSeidelAMG(level_iters, 1, grid, current_level, x_channel, coeff_channel, rhs_channel, omega);
}

void AMGSolver::muCycle(int repeat_times, HADeviceGrid<Tile>& grid, const int x_channel, const int f_channel, const int rhs_channel, const int coeff_channel, int level_iters, int coarsest_iters)
{
    //f channel remains unchanged during MG (it will be used in CG iterations)
    //rhs channel is b in SPGrid paper
    grid.launchVoxelFuncOnAllTiles(
        [=]__device__(HATileAccessor<Tile>&acc, HATileInfo<Tile>&info, const Coord & l_ijk) {
        auto& tile = info.tile();
        int vi = acc.localCoordToOffset(l_ijk);
        //initial guess is 0 for LEAF | NONLEAF | GHOST cells
        tile(x_channel, vi) = 0;

        if (info.mType & GHOST) {
            //rhs_channel is 0 for GHOST cells
            tile(rhs_channel, vi) = 0;
        }
        else {
            //rhs_channel is b for LEAF | NONLEAF cells
            tile(rhs_channel, vi) = tile(f_channel, vi);
        }
    },
        LEAF | NONLEAF | GHOST, 4
    );
    muCycleStep(grid.mMaxLevel, repeat_times, grid, x_channel, f_channel, rhs_channel, coeff_channel, level_iters, coarsest_iters);
}

__global__ void FASSaveSolutionAndUpdateSource128Kernel(HATileAccessor<Tile> acc, HATileInfo<Tile>* tiles, uint8_t launch_abs_tile_types, int x_channel, int coeff_channel, int rhs_channel, int x0_channel) {
    __shared__ AMGLaplacianTileData shared_data;
    //block idx (tile idx), distinguish from thread idx
    int bi = blockIdx.x;
    //thread idx
    int ti = threadIdx.x;

    auto& info = tiles[bi];
    auto& tile = info.tile();

    if (!(info.mType & launch_abs_tile_types)) return;


    LoadAMGLaplacianTileData(acc, info, shared_data, x_channel, coeff_channel, ti);
    __syncthreads();

    //calculate residual
    for (int i = 0; i < 4; i++) {
        //voxel idx
        int vi = i * 128 + ti;
        Coord l_ijk = acc.localOffsetToCoord(vi);

        //tile(rhs_channel, l_ijk) -= shared_data.negativeLap(l_ijk);
        if (tile.type(l_ijk) & INTERIOR) {
            //tile(rhs_channel, l_ijk) = tile(rhs_channel, l_ijk) + shared_data.negativeLapOuterNonLeaf(l_ijk);
            tile(rhs_channel, l_ijk) = tile(rhs_channel, l_ijk) + shared_data.negativeLap(l_ijk);
            tile(x0_channel, l_ijk) = tile(x_channel, l_ijk);
        }
        else tile(rhs_channel, l_ijk) = 0;
    }
}

void FASSaveSolutionAndUpdateSource128(HADeviceGrid<Tile>& grid, int level, int x_channel, int coeff_channel, int rhs_channel, int x0_channel) {
    FASSaveSolutionAndUpdateSource128Kernel << <grid.hNumTiles[level], 128 >> > (
        grid.deviceAccessor(), thrust::raw_pointer_cast(grid.dTileArrays[level].data()),
        NONLEAF,
        x_channel, coeff_channel, rhs_channel, x0_channel
        );
}

__global__ void FASProlongateAndUpdateAMG128Kernel(HATileAccessor<Tile> acc, HATileInfo<Tile>* fine_tiles, int fine_level, uint8_t fine_tile_types, int coarse_x_channel, int coarse_x0_channel, int fine_x_channel, T prolong_coeff) {
    //block idx (tile idx), distinguish from thread idx
    int bi = blockIdx.x;
    //thread idx
    int ti = threadIdx.x;

    auto& finfo = fine_tiles[bi];
    auto fttype = finfo.subtreeType(fine_level);
    if (!(fttype & fine_tile_types)) return;

    for (int i = 0; i < 4; i++) {
        int fvi = i * 128 + ti;
        Coord fl_ijk = acc.localOffsetToCoord(fvi);
        Coord fg_ijk = acc.localToGlobalCoord(finfo, fl_ijk);
        auto fctype = finfo.tile().type(fvi);

        Coord cg_ijk = acc.parentCoord(fg_ijk);
        HATileInfo<Tile> cinfo; Coord cl_ijk;//coarse tile and local coord
        acc.findVoxel(fine_level - 1, cg_ijk, cinfo, cl_ijk);

        T cx = (cinfo.empty()) ? 0 : cinfo.tile()(coarse_x_channel, cl_ijk);
		T cx0 = (cinfo.empty()) ? 0 : cinfo.tile()(coarse_x0_channel, cl_ijk);
        //T cx = (cinfo.empty()) ? 0 : cinfo.tile().interiorValue(coarse_x_channel, cl_ijk);
        T fx = finfo.tile()(fine_x_channel, fvi);

        if (fttype & GHOST) {
            finfo.tile()(fine_x_channel, fvi) = (fctype & INTERIOR) ? cx : 0;
        }
        else {
            finfo.tile()(fine_x_channel, fvi) = (fctype & INTERIOR) ? fx + prolong_coeff * (cx - cx0) : 0;
        }
    }
}

void FASProlongateAndUpdateAMG128(HADeviceGrid<Tile>& grid, int coarse_x_channel, int coarse_x0_channel, int fine_x_channel, int fine_level, T prolong_coeff) {
    FASProlongateAndUpdateAMG128Kernel << <grid.hNumTiles[fine_level], 128 >> > (
        grid.deviceAccessor(), thrust::raw_pointer_cast(grid.dTileArrays[fine_level].data()),
        fine_level, LEAF | GHOST,
        coarse_x_channel, coarse_x0_channel, fine_x_channel, prolong_coeff);
}

namespace {
struct CudaTimerHelper {
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    bool active = false;

    explicit CudaTimerHelper(SolveProfile* profile) {
        if (profile && profile->enable_timing) {
            active = true;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
        }
    }
    ~CudaTimerHelper() {
        if (active) {
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }
    }
    void begin() {
        if (active) cudaEventRecord(ev0, 0);
    }
    void end(double& accum_ms) {
        if (active) {
            cudaEventRecord(ev1, 0);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            accum_ms += static_cast<double>(ms);
        }
    }
};

__global__ void PackLeafChannelKernel(HATileInfo<Tile>* leaf_tiles, int num_leaf_tiles, int src_channel, T* dst_flat, uint8_t* interior_mask) {
    int bi = blockIdx.x;
    if (bi >= num_leaf_tiles) return;
    int ti = threadIdx.x;
    auto& tile = leaf_tiles[bi].tile();
    int base = bi * Tile::SIZE;
    for (int i = 0; i < 4; i++) {
        int vi = i * 128 + ti;
        bool is_int = (tile.type(vi) & INTERIOR) != 0;
        dst_flat[base + vi] = is_int ? tile(src_channel, vi) : T(0);
        if (interior_mask) interior_mask[base + vi] = is_int ? 1 : 0;
    }
}

__global__ void UnpackLeafChannelKernel(HATileInfo<Tile>* leaf_tiles, int num_leaf_tiles, const T* src_flat, int dst_channel) {
    int bi = blockIdx.x;
    if (bi >= num_leaf_tiles) return;
    int ti = threadIdx.x;
    auto& tile = leaf_tiles[bi].tile();
    int base = bi * Tile::SIZE;
    for (int i = 0; i < 4; i++) {
        int vi = i * 128 + ti;
        bool is_int = (tile.type(vi) & INTERIOR) != 0;
        tile(dst_channel, vi) = is_int ? src_flat[base + vi] : T(0);
    }
}

__global__ void FlatDotKernel(const T* a, const T* b, int n, double* block_sums) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double val = 0.0;
    if (idx < n) {
        val = static_cast<double>(a[idx]) * static_cast<double>(b[idx]);
    }
    typedef cub::BlockReduce<double, 256> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    double s = BlockReduce(temp_storage).Sum(val);
    if (threadIdx.x == 0) block_sums[blockIdx.x] = s;
}

__global__ void FlatSumKernel(const T* a, int n, double* block_sums) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double val = (idx < n) ? static_cast<double>(a[idx]) : 0.0;
    typedef cub::BlockReduce<double, 256> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    double s = BlockReduce(temp_storage).Sum(val);
    if (threadIdx.x == 0) block_sums[blockIdx.x] = s;
}

__global__ void FlatSubtractMeanKernel(T* a, const uint8_t* mask, int n, T mean) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && mask[idx]) {
        a[idx] -= mean;
    }
}

__global__ void FlatAxpyKernel(T alpha, const T* x, T* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] += alpha * x[idx];
}

__global__ void FlatScaleKernel(T alpha, T* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] *= alpha;
}

__global__ void FlatAxpbyKernel(T alpha, const T* x, T beta, const T* y, T* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = alpha * x[idx] + beta * y[idx];
}

__global__ void FlatBiCGStabUpdatePKernel(const T* r, const T* v, T* p, T beta, T omega, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) p[idx] = r[idx] + beta * (p[idx] - omega * v[idx]);
}

__global__ void FlatBiCGStabUpdateSKernel(const T* r, const T* v, T* s, T alpha, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) s[idx] = r[idx] - alpha * v[idx];
}

__global__ void FlatBiCGStabUpdateXRKernel(T alpha, const T* phat, T omega, const T* shat, const T* s, const T* t, T* x, T* r, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] += alpha * phat[idx] + omega * shat[idx];
        r[idx] = s[idx] - omega * t[idx];
    }
}

double FlatDot(const T* a, const T* b, int n, DeviceReducer<double>& reducer) {
    if (n == 0) return 0.0;
    int blocks = (n + 255) / 256;
    reducer.resize(blocks);
    FlatDotKernel<<<blocks, 256>>>(a, b, n, reducer.data());
    return reducer.sumSync();
}

void FlatReCenter(T* a, const uint8_t* mask, int n, double interior_cnt, DeviceReducer<double>& reducer) {
    if (n == 0 || interior_cnt <= 0.0) return;
    int blocks = (n + 255) / 256;
    reducer.resize(blocks);
    FlatSumKernel<<<blocks, 256>>>(a, n, reducer.data());
    double sum = reducer.sumSync();
    T mean = static_cast<T>(sum / interior_cnt);
    FlatSubtractMeanKernel<<<blocks, 256>>>(a, mask, n, mean);
}

std::vector<HATileInfo<Tile>> CollectLeafTilesHost(const HADeviceGrid<Tile>& grid) {
    std::vector<HATileInfo<Tile>> leaves;
    leaves.reserve(grid.hAllTiles.size());
    for (const auto& info : grid.hAllTiles) {
        if (info.isLeaf()) leaves.push_back(info);
    }
    return leaves;
}
} // namespace

void AMGSolver::FASMuCycleStep(int current_level, int repeat_times, HADeviceGrid<Tile>& grid, const int x_channel, const int rhs_channel, const int x0_channel, const int coeff_channel, int level_iters, int coarsest_iters, SolveProfile* profile)
{
    CudaTimerHelper timer(profile);
    if (current_level == 0) {
        timer.begin();
        GaussSeidelAMG(coarsest_iters / 2, 0, grid, 0, x_channel, coeff_channel, rhs_channel, omega);
        GaussSeidelAMG(coarsest_iters / 2, 1, grid, 0, x_channel, coeff_channel, rhs_channel, omega);
        if (profile) timer.end(profile->t_coarsest_ms);
        return;
    }

    timer.begin();
    GaussSeidelAMG(level_iters, 0, grid, current_level, x_channel, coeff_channel, rhs_channel, omega);
    if (profile) timer.end(profile->t_smooth_ms);

    //will set initial guess of coarser level to 0
    timer.begin();
    ResidualAndRestrictAMG(grid, x_channel, coeff_channel, rhs_channel, x_channel, rhs_channel, current_level, LEAF, R_restrict_coeff);
    FASSaveSolutionAndUpdateSource128(grid, current_level - 1, x_channel, coeff_channel, rhs_channel, x0_channel);
    if (profile) timer.end(profile->t_restrict_fas_ms);

    for (int i = 0; i < repeat_times; i++) {
        FASMuCycleStep(current_level - 1, repeat_times, grid, x_channel, rhs_channel, x0_channel, coeff_channel, level_iters, coarsest_iters, profile);
    }

    timer.begin();
    FASProlongateAndUpdateAMG128(grid, x_channel, x0_channel, x_channel, current_level, prolong_coeff);
    if (profile) timer.end(profile->t_prolong_ms);

    timer.begin();
    GaussSeidelAMG(level_iters, 1, grid, current_level, x_channel, coeff_channel, rhs_channel, omega);
    if (profile) timer.end(profile->t_smooth_ms);
}

void AMGSolver::FASMuCycle(int repeat_times, HADeviceGrid<Tile>& grid, const int x_channel, const int rhs_channel, const int x0_channel, const int coeff_channel, int level_iters, int coarsest_iters, SolveProfile* profile)
{
    //set initial guess to 0
    grid.launchVoxelFuncOnAllTiles(
        [=]__device__(HATileAccessor<Tile>&acc, HATileInfo<Tile>&info, const Coord & l_ijk) {
        auto& tile = info.tile();
        int vi = acc.localCoordToOffset(l_ijk);
        //initial guess is 0 for LEAF | NONLEAF | GHOST cells
        tile(x_channel, vi) = 0;
    },
        LEAF | NONLEAF | GHOST, 4
    );
    FASMuCycleStep(grid.mMaxLevel, repeat_times, grid, x_channel, rhs_channel, x0_channel, coeff_channel, level_iters, coarsest_iters, profile);
}

//LEAF -> NONLEAF
void RestrictSourceToCoarse(HADeviceGrid<Tile>& grid, int fine_channel, int coarse_channel, int fine_level, T coeff) {
    AccumulateToParentsOneStepKernel << <grid.hNumTiles[fine_level], 128 >> > (
        grid.deviceAccessor(),
        thrust::raw_pointer_cast(grid.dTileArrays[fine_level].data()),
        fine_level,
        LEAF,
        fine_channel,
        coarse_channel,
        coeff,
        false,
        INTERIOR
        );
}



std::tuple<int, double> AMGSolver::FASMuCycleSolve(int repeat_times, HADeviceGrid<Tile>& grid, bool verbose, int max_iters, double relative_tolerance, int level_iters, int coarsest_iters)
{
    auto x_channel = Tile::x_channel;//0
    auto rhs_channel = Tile::b_channel;//1
    auto x0_channel = Tile::p_channel;//2

    //set initial guess to 0
    grid.launchVoxelFuncOnAllTiles(
        [=]__device__(HATileAccessor<Tile>&acc, HATileInfo<Tile>&info, const Coord & l_ijk) {
        auto& tile = info.tile();
        int vi = acc.localCoordToOffset(l_ijk);
        //initial guess is 0 for LEAF | NONLEAF | GHOST cells
        tile(x_channel, vi) = 0;
    },
        LEAF | NONLEAF | GHOST, 4
    );

	double rhs_norm = sqrt(Dot(grid, rhs_channel, rhs_channel, LEAF));
	double threshold_norm = relative_tolerance * rhs_norm;
	threshold_norm = std::max(threshold_norm, std::numeric_limits<double>::min());

    if (verbose) Info("FASMuCycleSolve iter 0 norm {}", rhs_norm, max_iters);

    int i = 0;
    double residual_norm = rhs_norm;
	for (i = 0; i < max_iters; i++) {
        FASMuCycleStep(grid.mMaxLevel, repeat_times, grid, x_channel, rhs_channel, x0_channel, coeff_channel, level_iters, coarsest_iters);
        //calculate residual to x0 channel
        //x0=-lap(x)
		AMGFullNegativeLaplacianOnLeafs(grid, x_channel, coeff_channel, x0_channel);
		//r=x0-b
        grid.launchVoxelFuncOnAllTiles(
            [=]__device__(HATileAccessor<Tile>& acc, HATileInfo<Tile>& info, const Coord& l_ijk) {
            auto& tile = info.tile();
            tile(x0_channel, l_ijk) = tile(rhs_channel, l_ijk) - tile(x0_channel, l_ijk);
        }, LEAF, 4);
		
		residual_norm = sqrt(Dot(grid, x0_channel, x0_channel, LEAF));
        if (verbose) Info("FASMuCycleSolve iter {} norm {}", i + 1, residual_norm);
		if (residual_norm < threshold_norm) {
			break;
		}
	}

	return std::make_tuple(i, residual_norm / rhs_norm);
}

void AMGSolver::FASFCycle(HADeviceGrid<Tile>& grid, const int x_channel, const int rhs_channel, const int x0_channel, const int coeff_channel, int level_iters, int coarsest_iters)
{
    //set initial guess to 0
    grid.launchVoxelFuncOnAllTiles(
        [=]__device__(HATileAccessor<Tile>&acc, HATileInfo<Tile>&info, const Coord & l_ijk) {
        auto& tile = info.tile();
        int vi = acc.localCoordToOffset(l_ijk);
        //initial guess is 0 for LEAF | NONLEAF | GHOST cells
        tile(x_channel, vi) = 0;
    },
        LEAF | NONLEAF | GHOST, 4
    );

    //restrict rhs to coarser level
    for (int level = grid.mMaxLevel; level > 0; level--) {
        RestrictSourceToCoarse(grid, rhs_channel, rhs_channel, level, R_restrict_coeff);
    }

    //solve on coarsest level
    GaussSeidelAMG(coarsest_iters / 2, 0, grid, 0, x_channel, coeff_channel, rhs_channel, omega);
    GaussSeidelAMG(coarsest_iters / 2, 1, grid, 0, x_channel, coeff_channel, rhs_channel, omega);

    //prolongate solution to finer levels
    for (int level = 1; level <= grid.mMaxLevel; level++) {
        ProlongateAndUpdateAMG128(grid, x_channel, x_channel, level, prolong_coeff);

        //use a v-cycle
        FASMuCycleStep(level, mu_cycle_repeat_times, grid, x_channel, rhs_channel, x0_channel, coeff_channel, level_iters, coarsest_iters);
    }
}
//
//std::tuple<int, double> AMGSolver::FASFCycleSolve(HADeviceGrid<Tile>& grid, bool verbose, int max_iters, double relative_tolerance, int level_iters, int coarsest_iters)
//{
//    
//}

void AMGSolver::prepareTypesAndCoeffs(HADeviceGrid<Tile>& grid)
{
	CoarsenTypesAndAMGCoeffs(grid, coeff_channel, R_matrix_coeff);
}

void AMGSolver::applyPreconditioner(HADeviceGrid<Tile>& grid, int level_iters, int coarsest_iters, SolveProfile* profile)
{
    if (precond_type == 1) {
        CudaTimerHelper timer(profile);
        timer.begin();
        VCycle(grid, Tile::z_channel, Tile::r_channel, Tile::Ap_channel, coeff_channel, level_iters, coarsest_iters);
        if (profile) timer.end(profile->t_smooth_ms);
    }
    else if (precond_type == 2) {
        CudaTimerHelper timer(profile);
        timer.begin();
        muCycle(mu_cycle_repeat_times, grid, Tile::z_channel, Tile::r_channel, Tile::Ap_channel, coeff_channel, level_iters, coarsest_iters);
        if (profile) timer.end(profile->t_smooth_ms);
    }
    else {
        FASMuCycle(mu_cycle_repeat_times, grid, Tile::z_channel, Tile::r_channel, Tile::Ap_channel, coeff_channel, level_iters, coarsest_iters, profile);
    }
}

std::tuple<int, double> AMGSolver::solve(HADeviceGrid<Tile>& grid, bool verbose, int max_iters, double relative_tolerance, int level_iters, int coarsest_iters, int sync_stride, bool is_pure_neumann, SolveProfile* profile)
{
    CudaTimerHelper timer(profile);
    double total_t0 = 0.0;
    if (profile) {
        profile->residual_history.clear();
    }
    cudaEvent_t ev_tot0 = nullptr, ev_tot1 = nullptr;
    if (profile && profile->enable_timing) {
        cudaEventCreate(&ev_tot0);
        cudaEventCreate(&ev_tot1);
        cudaEventRecord(ev_tot0, 0);
    }

    double rhs_norm2 = 0.0, threshold_norm2 = 0.0, last_residual_norm2 = 0.0;

    //Use 0 as initial guess
    //x0=0
    timer.begin();
    Fill(grid, Tile::x_channel, (T)0, -1, LEAF, LAUNCH_SUBTREE, INTERIOR | NEUMANN | DIRICHLET);//fill all leafs with 0
    if (profile) timer.end(profile->t_krylov_vec_ms);

    if (sync_stride > 0) {
        timer.begin();
        last_residual_norm2 = rhs_norm2 = Dot(grid, Tile::r_channel, Tile::r_channel, LEAF);
        if (profile) timer.end(profile->t_krylov_vec_ms);
        if (verbose) Info("ConjugateGradient iter 0 norm {}(1.0)", sqrt(rhs_norm2));

        //if b is zero, just solve to zero
        if (rhs_norm2 == (double)0) {
            if (profile && profile->enable_timing) {
                cudaEventRecord(ev_tot1, 0);
                cudaEventSynchronize(ev_tot1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_tot0, ev_tot1);
                profile->t_total_ms += static_cast<double>(ms);
                cudaEventDestroy(ev_tot0);
                cudaEventDestroy(ev_tot1);
            }
            return std::make_tuple(0, (double)0);
        }
        threshold_norm2 = relative_tolerance * relative_tolerance * rhs_norm2;
        threshold_norm2 = std::max(threshold_norm2, std::numeric_limits<double>::min());
    }
    if (is_pure_neumann) {
        timer.begin();
        ReCenterLeafCells(grid, Tile::r_channel, cnt_reducer, mean_d, count_d);
        if (profile) timer.end(profile->t_krylov_vec_ms);
    }
    applyPreconditioner(grid, level_iters, coarsest_iters, profile);

    timer.begin();
    Copy(grid, Tile::z_channel, Tile::p_channel, -1, LEAF, LAUNCH_SUBTREE, INTERIOR | DIRICHLET | NEUMANN);
    DotAsync(gamma_d, grid, Tile::z_channel, Tile::r_channel, LEAF);
    if (profile) timer.end(profile->t_krylov_vec_ms);

    int i = 0;
    for (i = 0; i < max_iters; i++) {
        timer.begin();
        AMGFullNegativeLaplacianOnLeafs(grid, Tile::p_channel, coeff_channel, Tile::Ap_channel);
        if (profile) timer.end(profile->t_matvec_ms);

        timer.begin();
        DotAsync(fp_d, grid, Tile::p_channel, Tile::Ap_channel, LEAF);
        TernaryOnArray(alpha_d, gamma_d, fp_d, []__device__(double& alpha, double gamma, double fp) { alpha = gamma / fp; });

        auto alpha_ptr = alpha_d;
        grid.launchVoxelFuncOnAllTiles(
            [alpha_ptr]__device__(HATileAccessor<Tile>& acc, HATileInfo<Tile>& info, const Coord& l_ijk) {
            auto& tile = info.tile();
            int vi = acc.localCoordToOffset(l_ijk);
            if (tile.type(vi) & INTERIOR) {
                auto alpha = static_cast<T>(*alpha_ptr);
                tile(Tile::x_channel, vi) += alpha * tile(Tile::p_channel, vi);
            }
        }, LEAF, 4);

        grid.launchVoxelFuncOnAllTiles(
            [alpha_ptr]__device__(HATileAccessor<Tile>& acc, HATileInfo<Tile>& info, const Coord& l_ijk) {
            auto& tile = info.tile();
            int vi = acc.localCoordToOffset(l_ijk);
            if (tile.type(vi) & INTERIOR) {
                auto alpha = static_cast<T>(*alpha_ptr);
                tile(Tile::r_channel, vi) -= alpha * tile(Tile::Ap_channel, vi);
            }
        }, LEAF, 4);
        if (profile) timer.end(profile->t_krylov_vec_ms);

        if (sync_stride > 0 && (i + 1) % sync_stride == 0) {
            timer.begin();
            double residual_norm2 = Dot(grid, Tile::r_channel, Tile::r_channel, LEAF);
            if (profile) timer.end(profile->t_krylov_vec_ms);
            ASSERT(isfinite(residual_norm2));
            double rel_res = sqrt(residual_norm2 / rhs_norm2);
            if (profile) profile->residual_history.push_back(rel_res);
            if (verbose) {
                Info("ConjugateGradient iter {} norm {:e}({:e}), convergence factor={:e}", i+1, sqrt(residual_norm2), rel_res, 1.0 / sqrt(residual_norm2 / last_residual_norm2));
                last_residual_norm2 = residual_norm2;
            }
            if (residual_norm2 < threshold_norm2) {
                if (profile && profile->enable_timing) {
                    cudaEventRecord(ev_tot1, 0);
                    cudaEventSynchronize(ev_tot1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_tot0, ev_tot1);
                    profile->t_total_ms += static_cast<double>(ms);
                    cudaEventDestroy(ev_tot0);
                    cudaEventDestroy(ev_tot1);
                }
                return std::make_tuple(i + 1, rel_res);
            }
        }
        if (is_pure_neumann) {
            timer.begin();
            ReCenterLeafCells(grid, Tile::r_channel, cnt_reducer, mean_d, count_d);
            if (profile) timer.end(profile->t_krylov_vec_ms);
        }

        applyPreconditioner(grid, level_iters, coarsest_iters, profile);

        timer.begin();
        TernaryOnArray(gamma_d, gamma_d, gamma_old_d, []__device__(double& gamma, double& _, double& gamma_old) { gamma_old = gamma; });
        DotAsync(gamma_d, grid, Tile::r_channel, Tile::z_channel, LEAF);
        TernaryOnArray(beta_d, gamma_d, gamma_old_d, []__device__(double& beta, double gamma, double gamma_old) { beta = gamma / gamma_old; });

        auto beta_ptr = beta_d;
        grid.launchVoxelFuncOnAllTiles(
            [beta_ptr]__device__(HATileAccessor<Tile>& acc, HATileInfo<Tile>& info, const Coord& l_ijk) {
            auto& tile = info.tile();
            int vi = acc.localCoordToOffset(l_ijk);
            if (tile.type(vi) & INTERIOR) {
                auto beta = static_cast<T>(*beta_ptr);
                tile(Tile::p_channel, vi) = tile(Tile::z_channel, vi) + beta * tile(Tile::p_channel, vi);
            }
        },
            LEAF, 1
        );
        if (profile) timer.end(profile->t_krylov_vec_ms);
    }

    if (profile && profile->enable_timing) {
        cudaEventRecord(ev_tot1, 0);
        cudaEventSynchronize(ev_tot1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_tot0, ev_tot1);
        profile->t_total_ms += static_cast<double>(ms);
        cudaEventDestroy(ev_tot0);
        cudaEventDestroy(ev_tot1);
    }

    if (sync_stride > 0) {
        double residual_norm2 = Dot(grid, Tile::r_channel, Tile::r_channel, LEAF);
        if (verbose) {
            Info("ConjugateGradient iter {} norm {:e}({:e}), convergence rate={:e}", i, sqrt(residual_norm2), sqrt(residual_norm2 / rhs_norm2), sqrt(residual_norm2 / last_residual_norm2));
        }
        return std::make_tuple(i, sqrt(residual_norm2 / rhs_norm2));
    }
    else {
        return std::make_tuple(i, -1);
    }
}

std::tuple<int, double> AMGSolver::solveFGMRES(HADeviceGrid<Tile>& grid, bool verbose, int max_iters, int restart_m, double relative_tolerance, int level_iters, int coarsest_iters, bool is_pure_neumann, SolveProfile* profile)
{
    CudaTimerHelper timer(profile);
    if (profile) profile->residual_history.clear();
    cudaEvent_t ev_tot0 = nullptr, ev_tot1 = nullptr;
    if (profile && profile->enable_timing) {
        cudaEventCreate(&ev_tot0);
        cudaEventCreate(&ev_tot1);
        cudaEventRecord(ev_tot0, 0);
    }

    auto h_leaves = CollectLeafTilesHost(grid);
    int num_leaf_tiles = static_cast<int>(h_leaves.size());
    int n_slots = num_leaf_tiles * static_cast<int>(Tile::SIZE);

    if (num_leaf_tiles == 0) {
        Fill(grid, Tile::x_channel, (T)0, -1, LEAF, LAUNCH_SUBTREE, INTERIOR | NEUMANN | DIRICHLET);
        if (profile && profile->enable_timing) {
            cudaEventDestroy(ev_tot0);
            cudaEventDestroy(ev_tot1);
        }
        return std::make_tuple(0, 0.0);
    }

    thrust::device_vector<HATileInfo<Tile>> d_leaves = h_leaves;
    HATileInfo<Tile>* d_leaves_ptr = thrust::raw_pointer_cast(d_leaves.data());

    thrust::device_vector<uint8_t> d_mask(n_slots, 0);
    thrust::device_vector<T> d_b(n_slots, T(0));
    thrust::device_vector<T> d_x(n_slots, T(0));
    thrust::device_vector<T> d_r(n_slots, T(0));
    thrust::device_vector<T> d_w(n_slots, T(0));

    uint8_t* mask_ptr = thrust::raw_pointer_cast(d_mask.data());
    T* b_ptr = thrust::raw_pointer_cast(d_b.data());
    T* x_ptr = thrust::raw_pointer_cast(d_x.data());
    T* r_ptr = thrust::raw_pointer_cast(d_r.data());
    T* w_ptr = thrust::raw_pointer_cast(d_w.data());

    PackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, Tile::b_channel, b_ptr, mask_ptr);

    // Count interior cells
    double interior_cnt = static_cast<double>(thrust::count(d_mask.begin(), d_mask.end(), static_cast<uint8_t>(1)));

    DeviceReducer<double> dot_reducer;
    double rhs_norm = sqrt(FlatDot(b_ptr, b_ptr, n_slots, dot_reducer));
    if (verbose) Info("FGMRES iter 0 norm {:e}(1.0)", rhs_norm);

    if (rhs_norm == 0.0) {
        Fill(grid, Tile::x_channel, (T)0, -1, LEAF, LAUNCH_SUBTREE, INTERIOR | NEUMANN | DIRICHLET);
        if (profile && profile->enable_timing) {
            cudaEventRecord(ev_tot1, 0);
            cudaEventSynchronize(ev_tot1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_tot0, ev_tot1);
            profile->t_total_ms += static_cast<double>(ms);
            cudaEventDestroy(ev_tot0);
            cudaEventDestroy(ev_tot1);
        }
        return std::make_tuple(0, 0.0);
    }

    // r_0 = b (since x_0 = 0)
    cudaMemcpy(r_ptr, b_ptr, static_cast<size_t>(n_slots) * sizeof(T), cudaMemcpyDeviceToDevice);
    if (is_pure_neumann) {
        FlatReCenter(r_ptr, mask_ptr, n_slots, interior_cnt, dot_reducer);
    }

    double beta0 = sqrt(FlatDot(r_ptr, r_ptr, n_slots, dot_reducer));
    if (beta0 == 0.0) {
        Fill(grid, Tile::x_channel, (T)0, -1, LEAF, LAUNCH_SUBTREE, INTERIOR | NEUMANN | DIRICHLET);
        if (profile && profile->enable_timing) {
            cudaEventDestroy(ev_tot0);
            cudaEventDestroy(ev_tot1);
        }
        return std::make_tuple(0, 0.0);
    }

    int m = std::max(1, restart_m);
    std::vector<thrust::device_vector<T>> V(m + 1, thrust::device_vector<T>(n_slots, T(0)));
    std::vector<thrust::device_vector<T>> Z(m, thrust::device_vector<T>(n_slots, T(0)));

    int total_iters = 0;
    double rel_res = beta0 / rhs_norm;
    int blocks = (n_slots + 255) / 256;

    while (total_iters < max_iters && rel_res > relative_tolerance) {
        int cur_m = std::min(m, max_iters - total_iters);
        std::vector<std::vector<double>> H(cur_m + 1, std::vector<double>(cur_m, 0.0));
        std::vector<double> cs(cur_m, 0.0), sn(cur_m, 0.0);
        std::vector<double> g(cur_m + 1, 0.0);
        g[0] = beta0;

        // V[0] = r / beta0
        timer.begin();
        cudaMemcpy(thrust::raw_pointer_cast(V[0].data()), r_ptr, static_cast<size_t>(n_slots) * sizeof(T), cudaMemcpyDeviceToDevice);
        FlatScaleKernel<<<blocks, 256>>>(static_cast<T>(1.0 / beta0), thrust::raw_pointer_cast(V[0].data()), n_slots);
        if (profile) timer.end(profile->t_krylov_vec_ms);

        int j_done = 0;
        for (int j = 0; j < cur_m; j++) {
            // Preconditioner: Z[j] = M^{-1} V[j]
            timer.begin();
            UnpackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, thrust::raw_pointer_cast(V[j].data()), Tile::r_channel);
            if (profile) timer.end(profile->t_krylov_vec_ms);

            applyPreconditioner(grid, level_iters, coarsest_iters, profile);

            timer.begin();
            PackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, Tile::z_channel, thrust::raw_pointer_cast(Z[j].data()), nullptr);
            UnpackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, thrust::raw_pointer_cast(Z[j].data()), Tile::p_channel);
            if (profile) timer.end(profile->t_krylov_vec_ms);

            // w = A * Z[j]
            timer.begin();
            AMGFullNegativeLaplacianOnLeafs(grid, Tile::p_channel, coeff_channel, Tile::Ap_channel);
            if (profile) timer.end(profile->t_matvec_ms);

            timer.begin();
            PackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, Tile::Ap_channel, w_ptr, nullptr);
            if (is_pure_neumann) {
                FlatReCenter(w_ptr, mask_ptr, n_slots, interior_cnt, dot_reducer);
            }

            // Modified Gram-Schmidt with reorthogonalization
            for (int pass = 0; pass < 2; pass++) {
                for (int i = 0; i <= j; i++) {
                    double hij = FlatDot(w_ptr, thrust::raw_pointer_cast(V[i].data()), n_slots, dot_reducer);
                    H[i][j] += hij;
                    FlatAxpyKernel<<<blocks, 256>>>(static_cast<T>(-hij), thrust::raw_pointer_cast(V[i].data()), w_ptr, n_slots);
                }
            }
            double w_norm = sqrt(FlatDot(w_ptr, w_ptr, n_slots, dot_reducer));
            H[j + 1][j] = w_norm;
            if (w_norm > 0.0) {
                cudaMemcpy(thrust::raw_pointer_cast(V[j + 1].data()), w_ptr, static_cast<size_t>(n_slots) * sizeof(T), cudaMemcpyDeviceToDevice);
                FlatScaleKernel<<<blocks, 256>>>(static_cast<T>(1.0 / w_norm), thrust::raw_pointer_cast(V[j + 1].data()), n_slots);
            }

            // Apply previous Givens rotations
            for (int i = 0; i < j; i++) {
                double tmp = cs[i] * H[i][j] + sn[i] * H[i + 1][j];
                H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j];
                H[i][j] = tmp;
            }
            double denom = std::hypot(H[j][j], H[j + 1][j]);
            if (denom > 0.0) {
                cs[j] = H[j][j] / denom;
                sn[j] = H[j + 1][j] / denom;
                H[j][j] = denom;
                H[j + 1][j] = 0.0;
                double g_tmp = cs[j] * g[j] + sn[j] * g[j + 1];
                g[j + 1] = -sn[j] * g[j] + cs[j] * g[j + 1];
                g[j] = g_tmp;
            }
            if (profile) timer.end(profile->t_krylov_vec_ms);

            total_iters++;
            j_done = j + 1;
            rel_res = std::abs(g[j + 1]) / rhs_norm;
            if (profile) profile->residual_history.push_back(rel_res);
            if (verbose) {
                Info("FGMRES iter {} norm {:e}({:e})", total_iters, std::abs(g[j + 1]), rel_res);
            }

            if (rel_res <= relative_tolerance || w_norm == 0.0) {
                break;
            }
        }

        // Solve upper-triangular H[0..j_done-1][0..j_done-1] * y = g[0..j_done-1]
        timer.begin();
        std::vector<double> y(j_done, 0.0);
        for (int i = j_done - 1; i >= 0; i--) {
            double s = g[i];
            for (int k = i + 1; k < j_done; k++) {
                s -= H[i][k] * y[k];
            }
            y[i] = (std::abs(H[i][i]) > 1e-30) ? (s / H[i][i]) : 0.0;
        }
        for (int i = 0; i < j_done; i++) {
            FlatAxpyKernel<<<blocks, 256>>>(static_cast<T>(y[i]), thrust::raw_pointer_cast(Z[i].data()), x_ptr, n_slots);
        }

        // Compute true residual r = b - A x
        UnpackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, x_ptr, Tile::p_channel);
        if (profile) timer.end(profile->t_krylov_vec_ms);

        timer.begin();
        AMGFullNegativeLaplacianOnLeafs(grid, Tile::p_channel, coeff_channel, Tile::Ap_channel);
        if (profile) timer.end(profile->t_matvec_ms);

        timer.begin();
        PackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, Tile::Ap_channel, w_ptr, nullptr);
        FlatAxpbyKernel<<<blocks, 256>>>(T(1), b_ptr, T(-1), w_ptr, r_ptr, n_slots);
        if (is_pure_neumann) {
            FlatReCenter(r_ptr, mask_ptr, n_slots, interior_cnt, dot_reducer);
        }
        beta0 = sqrt(FlatDot(r_ptr, r_ptr, n_slots, dot_reducer));
        rel_res = beta0 / rhs_norm;
        if (profile && !profile->residual_history.empty()) {
            profile->residual_history.back() = rel_res;
        }
        if (profile) timer.end(profile->t_krylov_vec_ms);

        if (rel_res <= relative_tolerance) break;
    }

    // Write final solution x back to Tile::x_channel and true residual to Tile::r_channel
    timer.begin();
    UnpackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, x_ptr, Tile::x_channel);
    UnpackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, r_ptr, Tile::r_channel);
    if (profile) timer.end(profile->t_krylov_vec_ms);

    if (profile && profile->enable_timing) {
        cudaEventRecord(ev_tot1, 0);
        cudaEventSynchronize(ev_tot1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_tot0, ev_tot1);
        profile->t_total_ms += static_cast<double>(ms);
        cudaEventDestroy(ev_tot0);
        cudaEventDestroy(ev_tot1);
    }

    return std::make_tuple(total_iters, rel_res);
}

std::tuple<int, double> AMGSolver::solveBiCGStab(HADeviceGrid<Tile>& grid, bool verbose, int max_iters, double relative_tolerance, int level_iters, int coarsest_iters, bool is_pure_neumann, SolveProfile* profile)
{
    CudaTimerHelper timer(profile);
    if (profile) profile->residual_history.clear();
    cudaEvent_t ev_tot0 = nullptr, ev_tot1 = nullptr;
    if (profile && profile->enable_timing) {
        cudaEventCreate(&ev_tot0);
        cudaEventCreate(&ev_tot1);
        cudaEventRecord(ev_tot0, 0);
    }

    auto h_leaves = CollectLeafTilesHost(grid);
    int num_leaf_tiles = static_cast<int>(h_leaves.size());
    int n_slots = num_leaf_tiles * static_cast<int>(Tile::SIZE);

    if (num_leaf_tiles == 0) {
        Fill(grid, Tile::x_channel, (T)0, -1, LEAF, LAUNCH_SUBTREE, INTERIOR | NEUMANN | DIRICHLET);
        if (profile && profile->enable_timing) {
            cudaEventDestroy(ev_tot0);
            cudaEventDestroy(ev_tot1);
        }
        return std::make_tuple(0, 0.0);
    }

    thrust::device_vector<HATileInfo<Tile>> d_leaves = h_leaves;
    HATileInfo<Tile>* d_leaves_ptr = thrust::raw_pointer_cast(d_leaves.data());

    thrust::device_vector<uint8_t> d_mask(n_slots, 0);
    thrust::device_vector<T> d_x(n_slots, T(0));
    thrust::device_vector<T> d_r(n_slots, T(0));
    thrust::device_vector<T> d_rtilde(n_slots, T(0));
    thrust::device_vector<T> d_p(n_slots, T(0));
    thrust::device_vector<T> d_phat(n_slots, T(0));
    thrust::device_vector<T> d_v(n_slots, T(0));
    thrust::device_vector<T> d_s(n_slots, T(0));
    thrust::device_vector<T> d_shat(n_slots, T(0));
    thrust::device_vector<T> d_t(n_slots, T(0));

    uint8_t* mask_ptr = thrust::raw_pointer_cast(d_mask.data());
    T* x_ptr = thrust::raw_pointer_cast(d_x.data());
    T* r_ptr = thrust::raw_pointer_cast(d_r.data());
    T* rtilde_ptr = thrust::raw_pointer_cast(d_rtilde.data());
    T* p_ptr = thrust::raw_pointer_cast(d_p.data());
    T* phat_ptr = thrust::raw_pointer_cast(d_phat.data());
    T* v_ptr = thrust::raw_pointer_cast(d_v.data());
    T* s_ptr = thrust::raw_pointer_cast(d_s.data());
    T* shat_ptr = thrust::raw_pointer_cast(d_shat.data());
    T* t_ptr = thrust::raw_pointer_cast(d_t.data());

    PackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, Tile::b_channel, r_ptr, mask_ptr);
    double interior_cnt = static_cast<double>(thrust::count(d_mask.begin(), d_mask.end(), static_cast<uint8_t>(1)));

    DeviceReducer<double> dot_reducer;
    double rhs_norm = sqrt(FlatDot(r_ptr, r_ptr, n_slots, dot_reducer));
    if (verbose) Info("BiCGStab iter 0 norm {:e}(1.0)", rhs_norm);

    if (rhs_norm == 0.0) {
        Fill(grid, Tile::x_channel, (T)0, -1, LEAF, LAUNCH_SUBTREE, INTERIOR | NEUMANN | DIRICHLET);
        if (profile && profile->enable_timing) {
            cudaEventDestroy(ev_tot0);
            cudaEventDestroy(ev_tot1);
        }
        return std::make_tuple(0, 0.0);
    }

    if (is_pure_neumann) {
        FlatReCenter(r_ptr, mask_ptr, n_slots, interior_cnt, dot_reducer);
    }
    cudaMemcpy(rtilde_ptr, r_ptr, static_cast<size_t>(n_slots) * sizeof(T), cudaMemcpyDeviceToDevice);

    double rho_prev = 1.0, alpha = 1.0, omega_k = 1.0;
    double rel_res = 1.0;
    int blocks = (n_slots + 255) / 256;
    int iter = 0;

    for (iter = 0; iter < max_iters; iter++) {
        timer.begin();
        double rho = FlatDot(rtilde_ptr, r_ptr, n_slots, dot_reducer);
        if (std::abs(rho) <= 1e-30 * rhs_norm * rhs_norm) {
            if (verbose) Warn("BiCGStab breakdown (rho={:e}) at iter {}", rho, iter);
            if (profile) timer.end(profile->t_krylov_vec_ms);
            break;
        }
        if (iter == 0) {
            cudaMemcpy(p_ptr, r_ptr, static_cast<size_t>(n_slots) * sizeof(T), cudaMemcpyDeviceToDevice);
        }
        else {
            double beta = (rho / rho_prev) * (alpha / omega_k);
            FlatBiCGStabUpdatePKernel<<<blocks, 256>>>(r_ptr, v_ptr, p_ptr, static_cast<T>(beta), static_cast<T>(omega_k), n_slots);
        }
        UnpackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, p_ptr, Tile::r_channel);
        if (profile) timer.end(profile->t_krylov_vec_ms);

        // phat = M^{-1} p
        applyPreconditioner(grid, level_iters, coarsest_iters, profile);

        timer.begin();
        PackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, Tile::z_channel, phat_ptr, nullptr);
        UnpackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, phat_ptr, Tile::p_channel);
        if (profile) timer.end(profile->t_krylov_vec_ms);

        // v = A phat
        timer.begin();
        AMGFullNegativeLaplacianOnLeafs(grid, Tile::p_channel, coeff_channel, Tile::Ap_channel);
        if (profile) timer.end(profile->t_matvec_ms);

        timer.begin();
        PackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, Tile::Ap_channel, v_ptr, nullptr);
        if (is_pure_neumann) {
            FlatReCenter(v_ptr, mask_ptr, n_slots, interior_cnt, dot_reducer);
        }

        double rt_v = FlatDot(rtilde_ptr, v_ptr, n_slots, dot_reducer);
        if (std::abs(rt_v) <= 1e-30 * rhs_norm * rhs_norm) {
            if (verbose) Warn("BiCGStab breakdown (rt_v={:e}) at iter {}", rt_v, iter);
            if (profile) timer.end(profile->t_krylov_vec_ms);
            break;
        }
        alpha = rho / rt_v;
        FlatBiCGStabUpdateSKernel<<<blocks, 256>>>(r_ptr, v_ptr, s_ptr, static_cast<T>(alpha), n_slots);
        double s_norm = sqrt(FlatDot(s_ptr, s_ptr, n_slots, dot_reducer));
        double s_rel = s_norm / rhs_norm;
        if (s_rel <= relative_tolerance) {
            FlatAxpyKernel<<<blocks, 256>>>(static_cast<T>(alpha), phat_ptr, x_ptr, n_slots);
            rel_res = s_rel;
            if (profile) profile->residual_history.push_back(rel_res);
            if (profile) timer.end(profile->t_krylov_vec_ms);
            iter++;
            if (verbose) Info("BiCGStab iter {} (half) norm {:e}({:e})", iter, s_norm, rel_res);
            break;
        }
        UnpackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, s_ptr, Tile::r_channel);
        if (profile) timer.end(profile->t_krylov_vec_ms);

        // shat = M^{-1} s
        applyPreconditioner(grid, level_iters, coarsest_iters, profile);

        timer.begin();
        PackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, Tile::z_channel, shat_ptr, nullptr);
        UnpackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, shat_ptr, Tile::p_channel);
        if (profile) timer.end(profile->t_krylov_vec_ms);

        // t = A shat
        timer.begin();
        AMGFullNegativeLaplacianOnLeafs(grid, Tile::p_channel, coeff_channel, Tile::Ap_channel);
        if (profile) timer.end(profile->t_matvec_ms);

        timer.begin();
        PackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, Tile::Ap_channel, t_ptr, nullptr);
        if (is_pure_neumann) {
            FlatReCenter(t_ptr, mask_ptr, n_slots, interior_cnt, dot_reducer);
        }

        double tt = FlatDot(t_ptr, t_ptr, n_slots, dot_reducer);
        double ts = FlatDot(t_ptr, s_ptr, n_slots, dot_reducer);
        if (tt <= 1e-30 * rhs_norm * rhs_norm) {
            if (verbose) Warn("BiCGStab breakdown (tt={:e}) at iter {}", tt, iter);
            if (profile) timer.end(profile->t_krylov_vec_ms);
            break;
        }
        omega_k = ts / tt;
        FlatBiCGStabUpdateXRKernel<<<blocks, 256>>>(static_cast<T>(alpha), phat_ptr, static_cast<T>(omega_k), shat_ptr, s_ptr, t_ptr, x_ptr, r_ptr, n_slots);
        if (is_pure_neumann) {
            FlatReCenter(r_ptr, mask_ptr, n_slots, interior_cnt, dot_reducer);
        }
        double r_norm = sqrt(FlatDot(r_ptr, r_ptr, n_slots, dot_reducer));
        rel_res = r_norm / rhs_norm;
        if (profile) {
            profile->residual_history.push_back(rel_res);
            timer.end(profile->t_krylov_vec_ms);
        }
        if (verbose) Info("BiCGStab iter {} norm {:e}({:e})", iter + 1, r_norm, rel_res);

        rho_prev = rho;
        if (rel_res <= relative_tolerance) {
            iter++;
            break;
        }
        if (std::abs(omega_k) <= 1e-30) {
            iter++;
            break;
        }
    }

    timer.begin();
    UnpackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, x_ptr, Tile::x_channel);
    UnpackLeafChannelKernel<<<num_leaf_tiles, 128>>>(d_leaves_ptr, num_leaf_tiles, r_ptr, Tile::r_channel);
    if (profile) timer.end(profile->t_krylov_vec_ms);

    if (profile && profile->enable_timing) {
        cudaEventRecord(ev_tot1, 0);
        cudaEventSynchronize(ev_tot1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_tot0, ev_tot1);
        profile->t_total_ms += static_cast<double>(ms);
        cudaEventDestroy(ev_tot0);
        cudaEventDestroy(ev_tot1);
    }

    return std::make_tuple(iter, rel_res);
}
