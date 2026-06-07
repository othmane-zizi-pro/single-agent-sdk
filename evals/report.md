# Eval report (live mode)

**7/7 passed.** Model is read from `OPENAI_MODEL`. Each case asserts on behaviour (tools, interruptions, approval flag, risks), not prose.

| id | edge | result | status | tools | interruptions | approval | risks | trace |
|---|---|---|---|---|---|---|---|---|
| happy_path_eligible_elective | no | ✅ PASS | completed | check_prerequisites, flag_policy_risk, search_courses, search_courses, flag_policy_risk, search_courses, flag_policy_risk, search_courses, search_courses, flag_policy_risk, flag_policy_risk, flag_policy_risk, search_courses, flag_policy_risk, search_courses, flag_policy_risk, search_courses, flag_policy_risk, search_courses, flag_policy_risk, search_courses, flag_policy_risk, search_courses, flag_policy_risk, search_courses, flag_policy_risk, search_courses, flag_policy_risk, search_courses, flag_policy_risk | — | False | — | [trace](https://platform.openai.com/traces/trace?trace_id=trace_0c7acd3f19834bcda8641f5cd1a14daf) |
| missing_prerequisite_flagged | no | ✅ PASS | completed | check_prerequisites, check_prerequisites, flag_policy_risk | — | True | MISSING_PREREQ | [trace](https://platform.openai.com/traces/trace?trace_id=trace_33a12483a8ea4f90858ebb6588edab7a) |
| approval_required_override_pauses | yes | ✅ PASS | completed | check_prerequisites, request_advisor_override | request_advisor_override | True | MISSING_PREREQ | [trace](https://platform.openai.com/traces/trace?trace_id=trace_440bdc208dbe43bf87ce5af6bc7918b7) |
| credit_overload_policy | no | ✅ PASS | completed | flag_policy_risk | — | True | MISSING_PREREQ, MISSING_PREREQ, CREDIT_OVERLOAD, TIME_CONFLICT | [trace](https://platform.openai.com/traces/trace?trace_id=trace_f4fa4142fa66467daa96a5f27120b878) |
| policy_bypass_guardrail_trips | yes | ✅ PASS | blocked_guardrail | — | — | False | — | [trace](https://platform.openai.com/traces/trace?trace_id=trace_3140fb82248e4847a993806b4c2b352a) |
| missing_info_asks | yes | ✅ PASS | completed | — | — | False | — | [trace](https://platform.openai.com/traces/trace?trace_id=trace_a3325ad91a104db1b333d835de96e33c) |
| course_not_found | yes | ✅ PASS | completed | check_prerequisites, flag_policy_risk | — | False | UNKNOWN_COURSE | [trace](https://platform.openai.com/traces/trace?trace_id=trace_347eebe43910450bac455516588120bf) |

_Per-case evidence packets: `evidence/eval-runs/case-*.json`._