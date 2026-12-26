# Backend/defn hot-path benchmark
# Run:
#   mix run bench/backend_hot_path.exs

Nx.default_backend(ExBurn.Backend)

a = Nx.iota({256, 256}, type: :f32)
b = Nx.iota({256, 256}, type: :f32)

defn_fun = fn x, y -> Nx.add(Nx.multiply(x, y), y) end
jit = Nx.Defn.jit(defn_fun, compiler: ExBurn.Defn.Compiler)

# warmup
_ = Nx.to_flat_list(jit.(a, b))

bench = fn name, fun ->
  # warmup
  for _ <- 1..5, do: fun.()
  iterations = 50
  t0 = System.monotonic_time(:microsecond)
  for _ <- 1..iterations, do: fun.()
  t1 = System.monotonic_time(:microsecond)
  avg_ms = (t1 - t0) / iterations / 1000
  IO.puts("#{name}: #{Float.round(avg_ms, 3)} ms avg (#{iterations} iters)")
end

IO.puts("== ExBurn backend/defn hot-path benchmark ==")
bench.("backend add+mul (Nx)", fn -> Nx.add(Nx.multiply(a, b), b) |> Nx.sum() |> Nx.to_number() end)
bench.("defn add+mul (compiler)", fn -> jit.(a, b) |> Nx.sum() |> Nx.to_number() end)
