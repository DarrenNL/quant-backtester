"""
Fama-MacBeth regression and GRS test for factor models.
Extracted from MGT595 Quantitative Investing (Week 6/7) for use with quant-backtester.
"""
import numpy as np
import pandas as pd
import scipy.stats
import statsmodels.api as sm
import statsmodels.formula.api as smf


def fit_FM(
    portfolio_df: pd.DataFrame,
    factor_df: pd.DataFrame,
) -> tuple:
    """
    Fama-MacBeth: time-series betas, then cross-sectional gammas.

    Parameters
    ----------
    portfolio_df : DataFrame
        Columns = portfolio returns, index = dates.
    factor_df : DataFrame
        Columns = factors, index = dates (aligned with portfolio_df).

    Returns
    -------
    beta_df : DataFrame
        Cross-section betas (portfolios x factors + Intercept).
    resid_df : DataFrame
        Time-series residuals.
    gamma_df : DataFrame
        Time-series of gamma estimates (dates x factors).
    gamma_agg : DataFrame
        Aggregate gamma (mean, std, std_err, tstat).
    """
    pf_lab = list(portfolio_df.columns)
    factor_lab = list(factor_df.columns)
    df = portfolio_df.merge(factor_df, right_index=True, left_index=True)

    beta_l = []
    resid_dict = {}
    for c in pf_lab:
        df_c = df[[c] + factor_lab].dropna()
        formula = "%s ~ %s" % (c, " + ".join(factor_lab))
        mod = smf.ols(formula, data=df_c)
        fit = mod.fit()
        beta_l.append(fit.params)
        resid_dict[c] = fit.resid
    beta_df = pd.DataFrame(beta_l, index=pf_lab)
    resid_df = pd.DataFrame(resid_dict)

    beta_lab = list(beta_df.columns)
    beta_ni_lab = [c for c in beta_lab if c != "Intercept"]

    gamma_l = []
    for m in df.index.values:
        df_m = df[df.index == m][pf_lab].T
        df_m = df_m[m]
        df_m.name = "ret"
        df_m = pd.concat([df_m, beta_df[beta_ni_lab]], axis=1)
        mod = smf.ols("ret ~ %s" % " + ".join(beta_ni_lab), data=df_m)
        fit = mod.fit()
        gamma_l.append(fit.params)
    gamma_df = pd.DataFrame(gamma_l, columns=beta_lab, index=df.index)

    gamma_agg = gamma_df.aggregate(["mean", "std", "count"]).T
    gamma_agg["std_err"] = gamma_agg["std"] / np.sqrt(gamma_agg["count"])
    gamma_agg["tstat"] = gamma_agg["mean"] / gamma_agg["std_err"]
    gamma_agg = gamma_agg.T

    return beta_df, resid_df, gamma_df, gamma_agg


def GRS_test(
    port_df: pd.DataFrame,
    factor_df: pd.DataFrame,
    rf: pd.Series,
) -> tuple:
    """
    Time-series regressions and GRS test of joint alpha = 0.

    Parameters
    ----------
    port_df : DataFrame
        Columns = portfolio returns, index = dates.
    factor_df : DataFrame
        Columns = factors, index = dates.
    rf : Series
        Risk-free rate, index = dates.

    Returns
    -------
    port_agg : DataFrame
        Mean, std, and (annualized) Sharpe for each portfolio.
    params : DataFrame
        Alphas and betas with t-stats from TS regression.
    grs : float
        GRS test statistic.
    grs_pval : float
        p-value for GRS test.
    """
    pf_lab = list(port_df.columns)
    factor_lab = list(factor_df.columns)
    factor_df = factor_df[factor_df.index.isin(port_df.index)]
    rf = rf[rf.index.isin(port_df.index)]
    port_df = port_df[port_df.index.isin(factor_df.index)]
    rf = rf[rf.index.isin(factor_df.index)]

    port_agg = port_df.aggregate(["mean", "std"]).T
    port_agg["sr"] = port_agg["mean"] / port_agg["std"]
    port_agg["sr"] -= rf.mean() / port_agg["std"]
    port_agg["sr"] *= np.sqrt(12)

    alpha_l = []
    params_l = []
    resid_l = []
    for c in port_df.columns:
        mod = sm.OLS(port_df[c] - rf, sm.add_constant(factor_df))
        fit = mod.fit()
        params_l.append(fit.params)
        resid = fit.resid
        resid.name = c
        resid_l.append(resid)
    params = pd.DataFrame(params_l, index=port_df.columns)
    resid = pd.concat(resid_l, axis=1)

    T, N = port_df.shape
    L = factor_df.shape[1]
    factor_mn = factor_df.mean()
    factor_cov = factor_df.cov()
    factor_ssr = factor_mn.T.dot(np.linalg.inv(factor_cov)).dot(factor_mn)
    Sigma = resid.T.dot(resid) / (T - L - 1)
    alpha = params["const"]
    grs = alpha.T.dot(np.linalg.inv(Sigma)).dot(alpha)
    grs /= 1 + factor_ssr
    grs *= (T / N) * (T - N - L) / (T - L - 1)
    grs_pval = 1.0 - scipy.stats.f.cdf(grs, N, T - N - L)

    return port_agg, params, float(grs), float(grs_pval)
