"""Display names and plot ordering for Euler1D ablation models."""

MODEL_NAMES = {
    "A": "FNO-80",
    "B": r"LGNO ($\lambda_{\mathrm{hf}}=0$)",
    "C": "LGNO",
    "D": r"LGNO (no $\Pi_0$)",
}
TEX_NAMES = {
    "A": "FNO-80",
    "B": r"LGNO (\(\lambda_{\mathrm{hf}}=0\))",
    "C": "LGNO",
    "D": r"LGNO (no \(\Pi_0\))",
}
PLOT_ORDER = ("A", "C", "B", "D")
PLOT_ORDER_WITH_FNO64 = ("FNO-64", *PLOT_ORDER)
FNO64_COLOR = "tab:purple"
