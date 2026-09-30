# Model Compatibility

The final app uses the serialized Phase 7 model.

The compatibility class is defined before `joblib.load()` and implements
the feature-engineering contract expected by the serialized pipeline.

Engineered fields:
- has_vmail
- cs_calls_4plus
- cs_calls_log
- total_minutes
- avg_day_min_per_call
- intl_min_per_call
- intl_plan_x_day_minutes
- intl_plan_x_cs_calls

`Area code` is preserved as numeric to match the Phase 7 fitted preprocessing pipeline.
