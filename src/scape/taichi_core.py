import platform
import numpy as np
from itertools import product
import taichi as ti
import taichi.math as tm

pos_infinite = np.finfo('f').max  # 3.4028235e+38
neg_infinite = np.finfo('f').min  # -3.4028235e+38
PI = 3.141592653589793

# ==========================================
# Modification 1: Smart Initialization based on OS
# Apple Silicon (Metal) explicitly forbids f64. 
# Linux (CUDA) can safely use f64.
# ==========================================
if platform.system() == "Darwin":
    TARGET_ARCH = ti.metal
    TARGET_FP = ti.f32
    NP_DTYPE = np.float32
else:
    TARGET_ARCH = ti.gpu  # Automatically picks CUDA on Linux
    TARGET_FP = ti.f64
    NP_DTYPE = np.float64

ti.init(arch=TARGET_ARCH, default_fp=TARGET_FP)

if ti.cfg.arch in [ti.cuda, ti.metal, ti.gpu, ti.vulkan]:
    print(f"GPU is available. Taichi running on arch: {ti.cfg.arch} with precision: {TARGET_FP}")
else:
    print("GPU is not available. Running on CPU.")

"""
Author: Guangzhao Cheng, Lu Cheng
Date: 22.06.2023
(Modified for Cross-GPU compatibility & Strict Precision Handling)
"""

# ------------- base functions -------------
@ti.func
def my_log_taichi(x):
    log_x = tm.log(x)
    if x <= 0.0:
        log_x = neg_infinite
    return log_x

@ti.func
def logpdf_normal_taichi(x, mu, sigma):
    return -0.5 * ((x - mu) / sigma) ** 2 - tm.log(sigma) - 0.5 * tm.log(2 * PI)

@ti.func
def pdf_normal_taichi(x, mu, sigma):
    return tm.exp(-0.5 * ((x - mu) / sigma) ** 2) / tm.sqrt(2 * PI) / sigma

@ti.func
def logsumexp_taichi(x_mat: ti.types.ndarray(), idx: int):
    n = x_mat.shape[1]
    max_val = x_mat[idx, 0]
    sum_val = 0.0

    ti.loop_config(serialize=True)
    for i in range(n):
        if x_mat[idx, i] > max_val:
            max_val = x_mat[idx, i]

    ti.loop_config(serialize=True)
    for i in range(n):
        sum_val += tm.exp(x_mat[idx, i] - max_val)
    return tm.log(sum_val) + max_val

@ti.func
def loglik_l_xt_taichi(x, l, theta):
    utr_len = theta - x
    res = neg_infinite
    if l <= utr_len:
        res = -tm.log(utr_len)
    return res

@ti.func
def lik_l_xt_taichi(x, l, theta) -> float:
    utr_len = theta - x
    res = 0.0
    if l <= utr_len:
        res = 1 / utr_len
    return res

@ti.func
def loglik_x_st_pa_taichi(pa, theta, sigma_f):
    return logpdf_normal_taichi(pa - theta, 0, sigma_f)

@ti.func
def loglik_x_st_taichi(x, s, theta, mu_f, sigma_f):
    return logpdf_normal_taichi(x, theta + s - mu_f, sigma_f)

@ti.func
def lik_x_st_taichi(x, s, theta, mu_f, sigma_f):
    return pdf_normal_taichi(x, theta + s - mu_f, sigma_f)

@ti.func
def loglik_r_s_taichi(r, s):
    res = neg_infinite
    if r <= s:
        res = -tm.log(s)
    return res

@ti.func
def lik_r_s_taichi(r, s):
    res = 0.0
    if r <= s:
        res = 1 / s
    return res

# ------------- kernel functions -------------
@ti.kernel
def loglik_xlr_t_pa_kernel(x_arr: ti.types.ndarray(), l_arr: ti.types.ndarray(),
                           pa_arr: ti.types.ndarray(), loglik_arr: ti.types.ndarray(),
                           theta: float, sigma_f: float, n_frag: int):
    for i in range(n_frag):
        loglik_arr[i] = loglik_l_xt_taichi(x_arr[i], l_arr[i], theta) + \
                        loglik_x_st_pa_taichi(pa_arr[i], theta, sigma_f)


@ti.kernel
def loglik_xlr_t_r_known_kernel(x_arr: ti.types.ndarray(), l_arr: ti.types.ndarray(), r_arr: ti.types.ndarray(),
                                s_dis_arr: ti.types.ndarray(), pmf_s_arr: ti.types.ndarray(),
                                logpmf_s_arr: ti.types.ndarray(),
                                loglik_arr: ti.types.ndarray(),
                                tmp_mat: ti.types.ndarray(),
                                theta: float, mu_f: float, sigma_f: float):
    n_s = s_dis_arr.shape[0]
    n_frag = loglik_arr.shape[0]

    for i in range(n_frag):
        tmpn = 0.0
        for j in range(n_s):
            s = s_dis_arr[j]
            if s < r_arr[i]:
                tmp_mat[i, j] = neg_infinite
                continue
            else:
                tmpn += pmf_s_arr[j]
                tmp_mat[i, j] = loglik_r_s_taichi(r_arr[i], s) + loglik_x_st_taichi(x_arr[i], s, theta, mu_f, sigma_f) \
                                + loglik_l_xt_taichi(x_arr[i], l_arr[i], theta) + logpmf_s_arr[j]
        loglik_arr[i] = logsumexp_taichi(tmp_mat, i) - tm.log(tmpn)


@ti.kernel
def loglik_xlr_t_r_unknown_kernel(x_arr: ti.types.ndarray(), l_arr: ti.types.ndarray(), r_arr: ti.types.ndarray(),
                                  s_dis_arr: ti.types.ndarray(), pmf_s_arr: ti.types.ndarray(),
                                  logpmf_s_arr: ti.types.ndarray(),
                                  loglik_arr: ti.types.ndarray(),
                                  tmp_mat: ti.types.ndarray(),
                                  theta: float, mu_f: float, sigma_f: float):
    n_s = s_dis_arr.shape[0]
    n_frag = loglik_arr.shape[0]

    for i in range(n_frag):
        for j in range(n_s):
            s = s_dis_arr[j]
            tmp_mat[i, j] = -tm.log(s) + loglik_x_st_taichi(x_arr[i], s, theta, mu_f, sigma_f) \
                            + loglik_l_xt_taichi(x_arr[i], l_arr[i], theta) + logpmf_s_arr[j]

        loglik_arr[i] = logsumexp_taichi(tmp_mat, i)


@ti.kernel
def call_logp_theta_sum_kernel(all_theta: ti.types.ndarray(), logp_theta_arr: ti.types.ndarray(),
                               n_sel_theta: int, alpha: float, beta: float, min_ind: int) -> float:
    max_val = -3.4028235e+38
    for i in range(n_sel_theta):
        it = i + min_ind
        logp_theta_arr[i] = logpdf_normal_taichi(all_theta[it], alpha, beta)
        if logp_theta_arr[i] > max_val:
            max_val = logp_theta_arr[i]

    p_theta_sum = 0.0
    for i in range(n_sel_theta):
        p_theta_sum += tm.exp(logp_theta_arr[i] - max_val)

    logp_theta_sum = tm.log(p_theta_sum) + max_val
    return logp_theta_sum


@ti.kernel
def cal_res_kernel(loglik_xlr_t_arr: ti.types.ndarray(), logp_theta_arr: ti.types.ndarray(), res: ti.types.ndarray(),
                   tmp_mat: ti.types.ndarray(), logp_theta_sum: float, n_sel_theta: int, min_ind: int, n_frag: int):
    for j in range(n_frag):
        for i in range(n_sel_theta):
            it = i + min_ind
            tmp_mat[j, i] = loglik_xlr_t_arr[j, it] + logp_theta_arr[i] - logp_theta_sum
        res[j] = logsumexp_taichi(tmp_mat, j)


# ------------- interface functions -------------
# ==========================================
# Modification 2: Explicitly cast incoming NumPy arrays to NP_DTYPE
# This prevents apa_core.py from leaking float64 arrays into the Metal Kernel
# ==========================================

def loglik_xlr_t_pa(x_arr, l_arr, pa_arr, theta, sigma_f):
    x_arr = np.asarray(x_arr, dtype=NP_DTYPE)
    l_arr = np.asarray(l_arr, dtype=NP_DTYPE)
    pa_arr = np.asarray(pa_arr, dtype=NP_DTYPE)

    n_frag = len(x_arr)
    loglik_arr = np.zeros(n_frag, dtype=NP_DTYPE)
    loglik_xlr_t_pa_kernel(x_arr, l_arr, pa_arr, loglik_arr, float(theta), float(sigma_f), n_frag)
    return loglik_arr


def loglik_xlr_t_r_known(x_arr, l_arr, r_arr, s_dis_arr, pmf_s_arr, theta, mu_f, sigma_f):
    x_arr = np.asarray(x_arr, dtype=NP_DTYPE)
    l_arr = np.asarray(l_arr, dtype=NP_DTYPE)
    r_arr = np.asarray(r_arr, dtype=NP_DTYPE)
    s_dis_arr = np.asarray(s_dis_arr, dtype=NP_DTYPE)
    pmf_s_arr = np.asarray(pmf_s_arr, dtype=NP_DTYPE)

    n_frag, n_s = len(x_arr), len(s_dis_arr)
    loglik_arr = np.zeros(n_frag, dtype=NP_DTYPE)
    logpmf_s_arr = np.log(pmf_s_arr).astype(NP_DTYPE)
    tmp_mat = np.zeros((n_frag, n_s), dtype=NP_DTYPE) + neg_infinite

    loglik_xlr_t_r_known_kernel(x_arr, l_arr, r_arr, s_dis_arr, pmf_s_arr, logpmf_s_arr, loglik_arr,
                                tmp_mat, float(theta), float(mu_f), float(sigma_f))
    return loglik_arr


def loglik_xlr_t_r_unknown(x_arr, l_arr, r_arr, s_dis_arr, pmf_s_arr, theta, mu_f, sigma_f):
    x_arr = np.asarray(x_arr, dtype=NP_DTYPE)
    l_arr = np.asarray(l_arr, dtype=NP_DTYPE)
    r_arr = np.asarray(r_arr, dtype=NP_DTYPE)
    s_dis_arr = np.asarray(s_dis_arr, dtype=NP_DTYPE)
    pmf_s_arr = np.asarray(pmf_s_arr, dtype=NP_DTYPE)

    n_frag, n_s = len(x_arr), len(s_dis_arr)
    loglik_arr = np.zeros(n_frag, dtype=NP_DTYPE)
    logpmf_s_arr = np.log(pmf_s_arr).astype(NP_DTYPE)
    tmp_mat = np.zeros((n_frag, n_s), dtype=NP_DTYPE) + neg_infinite

    loglik_xlr_t_r_unknown_kernel(x_arr, l_arr, r_arr, s_dis_arr, pmf_s_arr,
                                  logpmf_s_arr, loglik_arr, tmp_mat,
                                  float(theta), float(mu_f), float(sigma_f))
    return loglik_arr


def loglik_marginal_lxr(alpha, beta, all_theta, loglik_xlr_t_arr):
    all_theta = np.asarray(all_theta, dtype=NP_DTYPE)
    loglik_xlr_t_arr = np.asarray(loglik_xlr_t_arr, dtype=NP_DTYPE)

    n_frag = loglik_xlr_t_arr.shape[0]

    min_ind = int(np.searchsorted(all_theta, alpha - 3 * beta, side='left'))
    max_ind = int(np.searchsorted(all_theta, alpha + 3 * beta, side='right') - 1)

    n_sel_theta = max_ind - min_ind + 1
    res = np.zeros(n_frag, dtype=NP_DTYPE)
    logp_theta_arr = np.zeros(n_sel_theta, dtype=NP_DTYPE)

    logp_theta_sum = call_logp_theta_sum_kernel(all_theta, logp_theta_arr,
                                                n_sel_theta, float(alpha), float(beta), min_ind)

    tmp_mat = np.zeros((n_frag, n_sel_theta), dtype=NP_DTYPE) + neg_infinite
    cal_res_kernel(loglik_xlr_t_arr, logp_theta_arr, res, tmp_mat, logp_theta_sum, n_sel_theta, min_ind, n_frag)
    return res


def get_loglik_marginal_tensor(all_theta, predef_beta_arr, loglik_xlr_t_arr):
    all_theta = np.asarray(all_theta, dtype=NP_DTYPE)
    predef_beta_arr = np.asarray(predef_beta_arr, dtype=NP_DTYPE)
    loglik_xlr_t_arr = np.asarray(loglik_xlr_t_arr, dtype=NP_DTYPE)

    n_alpha = len(all_theta)
    n_beta = len(predef_beta_arr)
    n_frag = loglik_xlr_t_arr.shape[0]
    res = np.zeros((n_alpha, n_beta, n_frag), dtype=NP_DTYPE) + neg_infinite

    for i, j in product(range(n_alpha), range(n_beta)):
        res[i, j] = loglik_marginal_lxr(all_theta[i], predef_beta_arr[j], all_theta, loglik_xlr_t_arr)

    return res