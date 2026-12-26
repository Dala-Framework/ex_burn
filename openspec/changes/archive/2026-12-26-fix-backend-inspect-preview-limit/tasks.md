# Tasks

## 1. Fix inspect preview limit

- [x] 1.1 Update `ExBurn.Backend.inspect/2` to cap preview behavior to the intended small-preview limit while respecting smaller inspect limits, and verify with `mix test test/backend_callbacks_test.exs --seed 0`.
- [x] 1.2 Run `mix format --check-formatted` and confirm no unrelated regressions in the touched backend inspect tests.
