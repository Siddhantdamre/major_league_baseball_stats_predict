| config | world | hold-out R^2 | 'CV' R^2 | oracle R^2 |
|---|---|---|---|---|
| main.py as written | noise | 0.301 (0.280 to 0.316) | 0.484 (0.422 to 0.539) | -0.001 (-0.001 to -0.000) |
| honest (no leaks) | noise | -0.068 (-0.117 to -0.050) | -0.113 (-0.133 to -0.089) | -0.001 (-0.001 to -0.000) |
| honest + recent_form_includes_current_ball | noise | 0.230 (0.165 to 0.265) | 0.192 (0.115 to 0.238) | -0.001 (-0.001 to -0.000) |
| honest + rolling_includes_current_ball | noise | -0.065 (-0.110 to -0.020) | -0.100 (-0.115 to -0.078) | -0.001 (-0.001 to -0.000) |
| honest + target_encoding_sees_own_runs | noise | -0.042 (-0.054 to -0.022) | -0.059 (-0.084 to -0.049) | -0.001 (-0.001 to -0.000) |
| honest + feature_selection_on_all_rows | noise | -0.055 (-0.101 to -0.029) | -0.111 (-0.146 to -0.085) | -0.001 (-0.001 to -0.000) |
| honest + cv_scores_training_rows | noise | -0.068 (-0.117 to -0.050) | 0.129 (0.062 to 0.154) | -0.001 (-0.001 to -0.000) |
| main.py as written | signal | 0.431 (0.391 to 0.447) | 0.589 (0.569 to 0.607) | 0.178 (0.154 to 0.190) |
| honest (no leaks) | signal | 0.124 (0.100 to 0.155) | 0.077 (0.026 to 0.114) | 0.178 (0.154 to 0.190) |
| honest + recent_form_includes_current_ball | signal | 0.423 (0.374 to 0.447) | 0.384 (0.360 to 0.404) | 0.178 (0.154 to 0.190) |
| honest + rolling_includes_current_ball | signal | 0.133 (0.100 to 0.152) | 0.072 (0.030 to 0.107) | 0.178 (0.154 to 0.190) |
| honest + target_encoding_sees_own_runs | signal | 0.127 (0.102 to 0.152) | 0.091 (0.059 to 0.120) | 0.178 (0.154 to 0.190) |
| honest + feature_selection_on_all_rows | signal | 0.123 (0.097 to 0.156) | 0.097 (0.054 to 0.135) | 0.178 (0.154 to 0.190) |
| honest + cv_scores_training_rows | signal | 0.124 (0.100 to 0.155) | 0.251 (0.221 to 0.265) | 0.178 (0.154 to 0.190) |
probe: {"main.py as written": {"runs": {"striker_recent_avg_runs_3": 10, "striker_encoded": 10, "non_striker_encoded": 10, "bowler_encoded": 10, "batting_team_encoded": 10, "bowling_team_encoded": 10}, "player_out": {"player_out_rolling_avg_5": 10}}, "honest (no leaks)": {"runs": {}, "player_out": {}}}
