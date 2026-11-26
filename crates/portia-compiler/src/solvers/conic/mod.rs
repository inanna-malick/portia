//! Conic QP/SOCP kernel (`Clarabel` diagonal-`P` KKT, orthonormal row-space reduction,
//! exact active-set cutting planes, and `d`-adaptive scale budgets).

pub mod active_set;
pub mod carrier;
pub mod qp;
pub mod scale;
pub mod subspace;
