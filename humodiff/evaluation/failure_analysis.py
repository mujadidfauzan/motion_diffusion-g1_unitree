"""Consolidate measured evidence and keep causal conclusions scoped."""

from humodiff.data.annotation import write_json_atomic
from humodiff.evaluation.common import required_json
from humodiff.models.analytical_skip import ANALYTICAL_SKIP


def _cause(status, supporting, contradictory, uncertainty):
    return {"status": status, "supporting_evidence": supporting,
            "contradictory_evidence": contradictory, "remaining_uncertainty": uncertainty}


def consolidate(run, output):
    baseline = required_json(run / "baseline/baseline_summary.json")
    audit = required_json(run / "audit/sampling_audit.json")
    oracle = required_json(run / "audit/oracle_reconstruction.json")
    trace = required_json(run / "denoising/trace_summary.json")
    timestep = required_json(run / "timestep_analysis/timestep_analysis.json")
    predictors = required_json(run / "predictor_comparison/predictor_comparison.json")
    span = required_json(run / "subspace_analysis/output_subspace_report.json")
    generated = baseline["groups"]["generated"]["overall"]
    rank, projection = span["rank"], span["noise_projection"]
    comparisons = [row["archive_comparison"]["status"] for row in trace["samples"]]
    decoded = audit.get("archived_decoding")
    statuses = {
        "scheduler": ("ruled out within tested scope" if audit["status"] == oracle["status"] == "passed"
                      and "mismatch" not in comparisons else "inconclusive"),
        "checkpoint": (
            "ruled out within tested scope"
            if all(audit["identity_checks"].values()) else "inconclusive"
        ),
        "normalization": ("ruled out within tested scope" if decoded and oracle["status"] == "passed" else "inconclusive"),
    }
    matched_recurrence = span["projected_reverse_recurrence_matches"]
    output_constraint = projection["affine_constraint_matches"]
    skip = span.get("architecture") == ANALYTICAL_SKIP
    end_energy = [row["outside_energy_ratio"] for item in span["reverse_traces"]
                  for row in item["snapshots"] if row["t"] == 0]
    energy_text = (f"Fraksi energi luar span di t=0 berkisar {min(end_energy):.3f}–{max(end_energy):.3f}."
                   if end_energy else "Tidak ada snapshot bersih t=0 yang berhasil disimpan.")
    floor = rank["population_affine_mse_floor"]
    floor_text = (f"Floor populasi affine {floor:.6f}." if floor is not None
                  else "Cabang analitis melepaskan batas affine pada epsilon total.")
    outside_growth = [item["measured_outside_rms_ratio"] for item in span["reverse_traces"]
                      if item["measured_outside_rms_ratio"] is not None]
    supported_rank = (
        all(value == "ruled out within tested scope" for value in statuses.values())
        and "matched" in comparisons
        and output_constraint and matched_recurrence and rank["rank"] < rank["output_dimension"]
        and not skip and end_energy and min(end_energy) > 0.5 and outside_growth and min(outside_growth) > 1
    )
    replay = predictors["random_replay"]["predictors"]
    causes = {
        "Kesalahan scheduler": _cause(
            statuses["scheduler"], audit["errors"] + (["Jejak dan arsip berbeda pada environment yang cocok."]
                                                       if "mismatch" in comparisons else []),
            [f"Audit berstatus {audit['status']}. Oracle berstatus {oracle['status']}.",
             f"Perbandingan hasil jejak dengan arsip: {comparisons}."],
            ["Cakupan oracle memakai satu window validation dan seluruh timestep scheduler."],
        ),
        "Kesalahan load checkpoint": _cause(
            statuses["checkpoint"], [name for name, ok in audit["identity_checks"].items() if not ok],
            [name for name, ok in audit["identity_checks"].items() if ok],
            ["Evaluasi memakai checkpoint yang dipilih, epoch dan SHA-256 dari arsip run."],
        ),
        "Kesalahan normalisasi atau decoding": _cause(
            statuses["normalization"], [] if decoded else audit["errors"],
            [f"Audit decoding arsip: {decoded}.", f"Round-trip normalisasi oracle: {oracle.get('roundtrip_normalized')}."],
            ["Cakupan mencakup array arsip yang terdecode dan satu window oracle dengan order XYZW."],
        ),
        "Bottleneck subruang output": _cause(
            "supported" if supported_rank else "inconclusive",
            [f"Rank numerik {rank['rank']} dari {rank['output_dimension']} dimensi output.",
             f"{floor_text} "
             f"Floor empiris {projection['empirical_affine_floor']:.6f}.",
             f"RMS kebocoran affine {projection['prediction_perpendicular_rms']:.3e}. "
             f"Recurrence cocok pada seluruh interval: {matched_recurrence}.",
             f"{energy_text} "
             f"Rasio pertumbuhan RMS luar span pada jejak: {[round(x, 3) for x in outside_growth]}."],
            [f"Error di dalam span juga terukur, sebesar {projection['additional_in_span_mse']:.6f}."],
            ["Jejak mencakup seed yang dipilih. Kesimpulan untuk arsip memerlukan audit lulus dan minimal satu replay arsip yang cocok.",
             "Besar efek perubahan arsitektur perlu kontrol yang dilatih ulang."],
        ),
        "Durasi training": _cause(
            "inconclusive", [f"Checkpoint terbaik tercatat pada epoch {span['checkpoint']['epoch']}."],
            [floor_text],
            ["Perlu pembanding dengan jumlah update berbeda pada arsitektur, data dan seed yang sama."],
        ),
        "Ukuran dataset": _cause(
            "inconclusive",
            [f"Window train {baseline['groups']['train']['overall']['requested']}. "
             f"Window validation {baseline['groups']['validation']['overall']['requested']}."],
            ["Mekanisme subruang diukur dari matriks checkpoint dan Gaussian target."],
            ["Perlu eksperimen jumlah data atau take yang terkontrol."],
        ),
        "Inductive bias temporal": _cause(
            "inconclusive", ["MLP meratakan window sebelum menerapkan layer dense."], [],
            ["Perlu pembanding temporal dengan protokol data dan sampling yang sama."],
        ),
        "Class conditioning": _cause(
            "inconclusive",
            [f"Jumlah warning kinematik per kelas: "
             f"{ {name: row['with_kinematic_warnings'] for name, row in baseline['groups']['generated'].items() if name != 'overall'} }."],
            ["Failure kinematik umum dapat terjadi pada setiap kelas meskipun label mengubah sebagian prediksi."],
            ["Penilaian fidelitas kelas membutuhkan analisis trajectory dan perbandingan seed berpasangan."],
        ),
    }
    recommendations = [
        "Jika audit gagal, periksa penyebab tersebut sebelum membandingkan arsitektur.",
        "Jika efek affine terdukung, bandingkan MLP lebih lebar dan MLP dengan analytical skip pada data dan budget update yang dipadankan.",
        "Bandingkan durasi training sebagai kontrol, lalu temporal U-Net atau Transformer dengan seed dan reference windows yang sama.",
        "Jadikan x0 prediction eksperimen terpisah dengan protokol penilaian trajectory yang sama.",
    ]
    report = {
        "checkpoint": baseline["checkpoint"], "generated": generated,
        "fixed_timestep_rows": len(timestep["rows"]),
        "random_replay_macro_mse": {key: value["macro_mse"] for key, value in replay.items()},
        "random_replay_environment_differences": predictors["random_replay"]["environment_differences"],
        "audit_status": audit["status"], "oracle_status": oracle["status"],
        "causes": causes, "controlled_followups": recommendations,
    }
    write_json_atomic(output / "failure_analysis.json", report)
    lines = [
        f"# HUMODIFF — {baseline.get('experiment_title', 'Analisis kegagalan MLP')}", "",
        f"Run memakai checkpoint epoch {baseline['checkpoint']['epoch']} dengan SHA-256 `{baseline['checkpoint']['sha256']}`.", "",
        f"Trajectory dihasilkan {generated['generated']}/{generated['requested']}, terdecode {generated['decoded']}, "
        f"dan memiliki warning kinematik {generated['with_kinematic_warnings']}.", "",
    ]
    for name, cause in causes.items():
        lines.extend((f"## {name}", "", f"**{cause['status']}**", ""))
        for title, key in (("Bukti pendukung", "supporting_evidence"),
                           ("Bukti yang melemahkan hipotesis", "contradictory_evidence"),
                           ("Ketidakpastian", "remaining_uncertainty")):
            lines.extend((f"### {title}", ""))
            lines.extend(f"- {item}" for item in (cause[key] or ["Belum terukur pada rangkaian ini."]))
            lines.append("")
    lines.extend(("## Eksperimen lanjutan yang dapat dikontrol", "",
                  *(f"- {item}" for item in recommendations), ""))
    (output / "failure_analysis.md").write_text("\n".join(lines), encoding="utf-8")
