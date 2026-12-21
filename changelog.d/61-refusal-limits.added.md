- **LD `Refusal` now carries `limit`, `limit_value`, `requested` and `chromosome`, so clients can
  report the recorded `t_far`, `t_partner` or `far_bp` a request crossed without looking it up;
  invalid refusals leave all four fields `None` (opengwas/ogquery#61).**
