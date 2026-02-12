# from pathlib import Path
# from datetime import datetime
# import json
# import logging

# logger = logging.getLogger(__name__)

# def detect_new_data(raw_dir: str, state_file: str = "outputs/.data_state.json") -> dict:
#     raw_path = Path(raw_dir)
#     if not raw_path.exists():
#         raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

#     # --- Scan current files ---
#     bmp_files = sorted({str(p) for p in raw_path.rglob("*.bmp")} |
#                        {str(p) for p in raw_path.rglob("*.BMP")})

#     current_count = len(bmp_files)
#     current_mtime = max((Path(f).stat().st_mtime for f in bmp_files), default=0)
#     current_mtime_str = (
#         datetime.fromtimestamp(current_mtime).isoformat()
#         if current_mtime else "none"
#     )

#     # --- Load previous state ---
#     state_path = Path(state_file)
#     prev_files = set()

#     if state_path.exists():
#         with open(state_path) as f:
#             prev = json.load(f)
#             prev_files = set(prev.get("seen_files", []))

#     # --- Identify NEW files ---
#     current_files = set(bmp_files)
#     new_files = sorted(list(current_files - prev_files))
#     has_new = len(new_files) > 0

#     # --- Save ONLY the NEW files (not everything) ---
#     state_path.parent.mkdir(parents=True, exist_ok=True)

#     with open(state_path, "w") as f:
#         json.dump({
#             "num_files": current_count,
#             "latest_mtime_epoch": current_mtime,
#             "latest_mtime": current_mtime_str,
#             "checked_at": datetime.now().isoformat(),
#             "seen_files": new_files   # <-- ONLY STORE NEW FILES
#         }, f, indent=2)

#     logger.info(
#         f"Data check: {current_count} files, latest={current_mtime_str}, "
#         f"new_files={len(new_files)}"
#     )

#     return {
#         "has_new_data": has_new,
#         "num_files": current_count,
#         "latest_mtime": current_mtime_str,
#         "new_files": new_files
#     }



# if __name__ == "__main__":
#     result = detect_new_data("data/raw")
#     print(result)

from orchestrator.flows import training_flow

training_flow(3,0.0001,4)