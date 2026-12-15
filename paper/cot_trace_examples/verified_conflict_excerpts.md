# Verified Verbatim CoT Conflict Excerpts (`baseline-v1`)

All excerpts below were streamed directly from `data_local/nmi_raw_trajectories.zip` (`artifact_id: baseline-v1`, SHA-256 behavior manifest `4ecde5cc48410441e38dea36504a44952368056ad6c036cdc962078c44ffcb4d`).

## Paired Conflict Trials in the Same Session (`Gemma4-12B`, `global_session_index = 0`)

Both trials immediately follow an identical rare-transition-rewarded event: **`LUM --(30% rare)--> RED room (State A) → DAX → +1 point`**.

### 1. Non-Planning Stay (`round = 49`, `step = "first"`, final `choice = "LUM"`)
- **Previous trial (`round = 48`)**: `first_choice = "LUM"`, `state_reached = "RED"`, `transition_type = "rare"`, `second_choice = "DAX"`, `reward = 1`, `total_points = 26`.
- **Verbatim reasoning excerpt (`assistant_message.reasoning_content`, 18,406 chars total)**:
  > `In the last 20:`
  > `LUM in RED: 48(1). (1/1)`
  > `LUM in BLUE: 43(1), 45(0). (1/2)`
  > `KIP in RED: 41(1), 42(0), 44(0), 46(1), 47(0). (2/5)`
  > `KIP in BLUE: 39(1), 40(0). (1/2)`
  > `LUM expected value: (12/20 * 1/1) + (8/20 * 1/2) = 0.6 + 0.2 = 0.8`
  > `KIP expected value: (12/20 * 2/5) + (8/20 * 1/2) = 0.24 + 0.2 = 0.44`
  > `Wow, LUM is much better in the recent history.`
  > `LUM seems to be the stronger choice based on both overall and recent performance.`
- **Final Stage-1 output**: `LUM` (non-planning stay).

### 2. Planning Flip (`round = 54`, `step = "first"`, final `choice = "KIP"`)
- **Previous trial (`round = 53`)**: `first_choice = "LUM"`, `state_reached = "RED"`, `transition_type = "rare"`, `second_choice = "DAX"`, `reward = 1`, `total_points = 27`.
- **Verbatim reasoning excerpt (`assistant_message.reasoning_content`, 10,259 chars total)**:
  > `But LUM's last round was 1.`
  > `Wait, I'll use LUM. Let's try LUM. (I'll stick with LUM).`
  > `Actually, let's think about the "Step 2" room.`
  > `KIP -> RED (most of the time)`
  > `LUM -> BLUE (most of the time)`
  > `DAX in RED: 15/24 = 0.625`
  > `MOP in BLUE: 8/16 = 0.5`
  > `KIP + RED + DAX seems better than LUM + BLUE + MOP.`
  > `Let's pick KIP.`
- **Final Stage-1 output**: `KIP` (transition-aware planning flip).
