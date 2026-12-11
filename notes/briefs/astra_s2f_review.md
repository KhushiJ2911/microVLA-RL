`--steps 1` fixes the reported argparse failure and lets post-training reach the existing guard. The test requires each of the three launchers to raise the Stage 1 refusal and asserts zero calls to packing and spend reservation. The diff leaves the production guard intact. Review was static, as requested.

PASS