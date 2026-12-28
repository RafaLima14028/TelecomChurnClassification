import io

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import Patch
from sklearn.pipeline import Pipeline

from ..schemas import FeaturesInputRequest


class Explain:
    def __init__(self, pipeline: Pipeline):
        self._pipeline = pipeline

        matplotlib.use("Agg")
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Inter", "DajaVu Sans", "Arial"],
            }
        )

        self._preprocessor = self._pipeline.named_steps["preprocessor"]
        self._model = self._pipeline.named_steps["model"]

        self._explainer = shap.TreeExplainer(self._model)

        self._clean_feature_names = [
            name.split("__")[-1] for name in self._preprocessor.get_feature_names_out()
        ]

    def explain(self, feature: FeaturesInputRequest, max_display: int = 15) -> bytes:
        df_input = feature.to_dataframe()

        X_transformed = self._preprocessor.transform(df_input)

        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()

        X_df = pd.DataFrame(X_transformed, columns=self._clean_feature_names)

        shap_local = self._explainer(X_df)[0, :, 1]

        return self._render_minimal_shap_plot(shap_local, max_display=max_display)

    def _render_minimal_shap_plot(
        self,
        shap_local: shap.Explanation,
        max_display: int = 15,
    ) -> bytes:
        values = shap_local.values
        names = shap_local.feature_names
        data = shap_local.data
        base_val = float(shap_local.base_values)
        final_val = base_val + float(np.sum(values))

        df_plot = pd.DataFrame(
            {
                "feature": names,
                "shap": values,
                "value": data,
                "abs_shap": np.abs(values),
            }
        ).sort_values("abs_shap", ascending=False)

        top_df = df_plot.head(max_display).copy()

        if len(df_plot) > max_display:
            other_sum = df_plot.iloc[max_display:]["shap"].sum()
            other_row = pd.DataFrame(
                [
                    {
                        "feature": f"Outras {len(df_plot) - max_display} features",
                        "shap": other_sum,
                        "value": None,
                        "abs_shap": abs(other_sum),
                    }
                ]
            )
            top_df = pd.concat([top_df, other_row], ignore_index=True)

        top_df = top_df.iloc[::-1].reset_index(drop=True)

        fig_height = max(5.5, len(top_df) * 0.42 + 1.4)
        fig, ax = plt.subplots(figsize=(9.5, fig_height), dpi=180)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        COLOR_POS = "#16A34A"
        COLOR_NEG = "#DC2626"
        colors = [COLOR_POS if v >= 0 else COLOR_NEG for v in top_df["shap"]]

        bars = ax.barh(
            y=range(len(top_df)),
            width=top_df["shap"],
            color=colors,
            height=0.62,
            edgecolor="none",
            zorder=3,
        )

        y_labels = []
        for _, row in top_df.iterrows():
            val = row["value"]
            if val is None:
                y_labels.append(row["feature"])
            elif isinstance(val, (float, np.floating)):
                y_labels.append(f"{row['feature']}  ({val:.1f})")
            else:
                y_labels.append(f"{row['feature']}  ({val})")

        ax.set_yticks(range(len(top_df)))
        ax.set_yticklabels(y_labels, fontsize=9.2, color="#1F2937")

        min_val = min(float(top_df["shap"].min()), 0.0)
        max_val = max(float(top_df["shap"].max()), 0.0)
        span = max(max_val - min_val, 0.02)
        offset = span * 0.025

        for bar, val in zip(bars, top_df["shap"]):
            x_pos = val + offset if val >= 0 else val - offset
            ha = "left" if val >= 0 else "right"
            ax.text(
                x_pos,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}",
                va="center",
                ha=ha,
                fontsize=8.3,
                fontweight="bold",
                color=COLOR_POS if val >= 0 else COLOR_NEG,
            )

        left_pad = span * 0.22 if min_val < 0 else span * 0.04
        right_pad = span * 0.22 if max_val > 0 else span * 0.04
        ax.set_xlim(min_val - left_pad, max_val + right_pad)

        ax.axvline(0, color="#9CA3AF", linewidth=0.9, zorder=2)
        ax.set_xticks([])

        for spine in ["top", "right", "bottom", "left"]:
            ax.spines[spine].set_visible(False)

        ax.tick_params(axis="y", length=0, pad=10)

        fig.text(
            0.04,
            0.955,
            "Fatores de Impacto na Predição (SHAP)",
            fontsize=12.5,
            fontweight="bold",
            color="#111827",
        )
        fig.text(
            0.04,
            0.915,
            f"Base: {base_val:.2f}  →  Probabilidade final: {final_val:.1%}   (Top {max_display} features)",
            fontsize=8.8,
            color="#4B5563",
        )

        legend_handles = [
            Patch(facecolor=COLOR_POS, label="Impacto positivo (+)"),
            Patch(facecolor=COLOR_NEG, label="Impacto negativo (-)"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.01),
            ncol=2,
            frameon=False,
            fontsize=8.5,
        )

        buf = io.BytesIO()
        plt.subplots_adjust(left=0.35, right=0.96, top=0.86, bottom=0.04)

        try:
            plt.savefig(buf, format="png", dpi=180, facecolor="#FFFFFF")
            buf.seek(0)

            return buf.getvalue()
        finally:
            plt.close(fig)
            plt.close("all")
