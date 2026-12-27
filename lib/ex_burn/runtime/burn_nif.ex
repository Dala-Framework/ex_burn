defmodule ExBurn.Runtime.BurnNif do
  @moduledoc """
  Default tensor runtime adapter backed by ExBurn's Rustler NIF (Burn/CubeCL).

  This adapter preserves the existing NIF-based behavior and is used as the
  default runtime by `ExBurn.Runtime`.
  """

  @behaviour ExBurn.Runtime

  @ops [
    :new_tensor,
    :zeros_tensor,
    :ones_tensor,
    :eye_tensor,
    :iota_tensor,
    :tensor_shape,
    :tensor_to_binary,
    :add_tensor,
    :sub_tensor,
    :mul_tensor,
    :div_tensor,
    :neg_tensor,
    :abs_tensor,
    :exp_tensor,
    :log_tensor,
    :sqrt_tensor,
    :pow_tensor,
    :sigmoid_tensor,
    :tanh_tensor,
    :relu_tensor,
    :silu_tensor,
    :mish_tensor,
    :log_sigmoid_tensor,
    :hard_tanh_tensor,
    :threshold_tensor,
    :rrelu_tensor,
    :hypot_tensor,
    :cosine_similarity,
    :pairwise_distance,
    :triplet_margin_loss,
    :sum_tensor,
    :mean_tensor,
    :max_tensor,
    :min_tensor,
    :matmul_tensor,
    :transpose_tensor,
    :dot_tensor,
    :reshape_tensor,
    :broadcast_tensor,
    :concat_tensor,
    :softmax_tensor,
    :layer_norm_tensor,
    :backward_tensor,
    :grad_tensor,
    :cross_entropy_loss,
    :mse_loss,
    :dropout,
    :random_tensor,
    :conv2d_tensor,
    :gpu_available,
    :device_name,
    :to_gpu,
    :to_cpu,
    :free_tensor
  ]

  @impl true
  def available_ops, do: @ops

  @impl true
  def handle(op, args) when is_atom(op) and is_list(args) do
    if op in @ops do
      do_handle(op, args)
    else
      {:error, %ExBurn.Error{op: op, reason: :unsupported_operation}}
    end
  end

  # -- Creation / inspection -------------------------------------------------

  defp do_handle(:new_tensor, [data, shape, type]),
    do: ok(:new_tensor, fn -> ExBurn.Nif.new_tensor(data, shape, type) end, [data, shape, type])

  defp do_handle(:zeros_tensor, [shape, type]),
    do: ok(:zeros_tensor, fn -> ExBurn.Nif.zeros_tensor(shape, type) end, [shape, type])

  defp do_handle(:ones_tensor, [shape, type]),
    do: ok(:ones_tensor, fn -> ExBurn.Nif.ones_tensor(shape, type) end, [shape, type])

  defp do_handle(:eye_tensor, [size, _type]),
    do: ok(:eye_tensor, fn -> ExBurn.Nif.eye_tensor(size, :f32) end, [size, :f32])

  defp do_handle(:iota_tensor, [shape, axis, _type]),
    do: ok(:iota_tensor, fn -> ExBurn.Nif.iota_tensor(shape, axis, :f32) end, [shape, axis, :f32])

  defp do_handle(:tensor_shape, [ref]),
    do: ok(:tensor_shape, fn -> ExBurn.Nif.tensor_shape(ref) end, [ref])

  defp do_handle(:tensor_to_binary, [ref]),
    do: ok(:tensor_to_binary, fn -> ExBurn.Nif.tensor_to_binary(ref) end, [ref])

  # -- Arithmetic / unary ----------------------------------------------------

  defp do_handle(:add_tensor, [a, b]), do: nif(:add_tensor, [a, b])
  defp do_handle(:sub_tensor, [a, b]), do: nif(:sub_tensor, [a, b])
  defp do_handle(:mul_tensor, [a, b]), do: nif(:mul_tensor, [a, b])
  defp do_handle(:div_tensor, [a, b]), do: nif(:div_tensor, [a, b])
  defp do_handle(:neg_tensor, [a]), do: nif(:neg_tensor, [a])
  defp do_handle(:abs_tensor, [a]), do: nif(:abs_tensor, [a])
  defp do_handle(:exp_tensor, [a]), do: nif(:exp_tensor, [a])
  defp do_handle(:log_tensor, [a]), do: nif(:log_tensor, [a])
  defp do_handle(:sqrt_tensor, [a]), do: nif(:sqrt_tensor, [a])
  defp do_handle(:pow_tensor, [a, exp]), do: nif(:pow_tensor, [a, exp])
  defp do_handle(:sigmoid_tensor, [a]), do: nif(:sigmoid_tensor, [a])
  defp do_handle(:tanh_tensor, [a]), do: nif(:tanh_tensor, [a])
  defp do_handle(:relu_tensor, [a]), do: nif(:relu_tensor, [a])
  defp do_handle(:silu_tensor, [a]), do: nif(:silu_tensor, [a])
  defp do_handle(:mish_tensor, [a]), do: nif(:mish_tensor, [a])
  defp do_handle(:log_sigmoid_tensor, [a]), do: nif(:log_sigmoid_tensor, [a])

  defp do_handle(:hard_tanh_tensor, [a, min_val, max_val]),
    do: nif(:hard_tanh_tensor, [a, min_val, max_val])

  defp do_handle(:threshold_tensor, [a, threshold, value]),
    do: nif(:threshold_tensor, [a, threshold, value])

  defp do_handle(:rrelu_tensor, [a, lower, upper, training]),
    do: nif(:rrelu_tensor, [a, lower, upper, training])

  defp do_handle(:hypot_tensor, [a, b]), do: nif(:hypot_tensor, [a, b])

  defp do_handle(:cosine_similarity, [a, b, dim, eps]),
    do: nif(:cosine_similarity, [a, b, dim, eps])

  defp do_handle(:pairwise_distance, [a, b, p, eps, keepdim]),
    do: nif(:pairwise_distance, [a, b, p, eps, keepdim])

  defp do_handle(:triplet_margin_loss, [anchor, positive, negative, margin, p, eps]),
    do: nif(:triplet_margin_loss, [anchor, positive, negative, margin, p, eps])

  # -- Reductions ------------------------------------------------------------

  defp do_handle(:sum_tensor, [a]), do: nif(:sum_tensor, [a])
  defp do_handle(:mean_tensor, [a]), do: nif(:mean_tensor, [a])
  defp do_handle(:max_tensor, [a]), do: nif(:max_tensor, [a])
  defp do_handle(:min_tensor, [a]), do: nif(:min_tensor, [a])

  # -- Linear algebra / shape ------------------------------------------------

  defp do_handle(:matmul_tensor, [a, b]), do: nif(:matmul_tensor, [a, b])
  defp do_handle(:transpose_tensor, [a]), do: nif(:transpose_tensor, [a])
  defp do_handle(:dot_tensor, [a, b]), do: nif(:dot_tensor, [a, b])
  defp do_handle(:reshape_tensor, [a, shape]), do: nif(:reshape_tensor, [a, shape])
  defp do_handle(:broadcast_tensor, [a, shape]), do: nif(:broadcast_tensor, [a, shape])
  defp do_handle(:concat_tensor, [a, b]), do: nif(:concat_tensor, [a, b])

  # -- NN / autodiff / loss / regularization --------------------------------

  defp do_handle(:softmax_tensor, [a, dim]), do: nif(:softmax_tensor, [a, dim])
  defp do_handle(:layer_norm_tensor, [a, dim, eps]), do: nif(:layer_norm_tensor, [a, dim, eps])

  defp do_handle(:backward_tensor, [a]),
    do: ok(:backward_tensor, fn -> ExBurn.Nif.backward_tensor(a) end, [a])

  defp do_handle(:grad_tensor, [tensor, var]), do: nif(:grad_tensor, [tensor, var])

  defp do_handle(:cross_entropy_loss, [pred, target]),
    do: nif(:cross_entropy_loss, [pred, target])

  defp do_handle(:mse_loss, [pred, target]), do: nif(:mse_loss, [pred, target])
  defp do_handle(:dropout, [tensor, prob]), do: nif(:dropout, [tensor, prob])

  # -- Random / conv (Nx-assisted, preserve existing behavior) ---------------

  defp do_handle(:random_tensor, [shape, type, low, high]),
    do: random_tensor(shape, type, low, high)

  defp do_handle(:conv2d_tensor, [input_ref, kernel_ref, stride, padding]),
    do: conv2d_tensor(input_ref, kernel_ref, stride, padding)

  # -- Device / memory -------------------------------------------------------

  defp do_handle(:gpu_available, []), do: {:ok, gpu_available?()}
  defp do_handle(:device_name, []), do: {:ok, device_name()}
  defp do_handle(:to_gpu, [tensor]), do: nif(:to_gpu, [tensor])
  defp do_handle(:to_cpu, [tensor]), do: nif(:to_cpu, [tensor])

  defp do_handle(:free_tensor, [ref]),
    do: ok(:free_tensor, fn -> ExBurn.Nif.free_tensor(ref) end, [ref])

  defp do_handle(op, _args), do: {:error, %ExBurn.Error{op: op, reason: :unsupported_operation}}

  defp nif(fun, args) do
    ok(fun, fn -> apply(ExBurn.Nif, fun, args) end, args)
  end

  defp ok(op, fun, args \\ []) do
    {:ok, fun.()}
  rescue
    e in ExBurn.Error ->
      {:error, %{e | op: e.op || op, details: e.details || %{args: safe_args(args)}}}

    e ->
      {:error,
       %ExBurn.Error{op: op, reason: Exception.message(e), details: %{args: safe_args(args)}}}
  end

  defp safe_args(args), do: Enum.map(args, &safe_arg/1)

  defp safe_arg(b) when is_binary(b), do: %{type: :binary, bytes: byte_size(b)}
  defp safe_arg(l) when is_list(l), do: l
  defp safe_arg(n) when is_number(n) or is_atom(n), do: n
  defp safe_arg(ref) when is_reference(ref), do: :ref
  defp safe_arg(%{__struct__: mod}), do: %{type: inspect(mod)}
  defp safe_arg(_), do: :opaque

  defp gpu_available? do
    try do
      ExBurn.Nif.gpu_available()
    rescue
      _ -> false
    end
  end

  defp device_name do
    try do
      ExBurn.Nif.device_name()
    rescue
      _ -> "Unknown"
    end
  end

  @random_nx_types %{
    "f32" => {:f, 32},
    "f64" => {:f, 64},
    "i32" => {:s, 32},
    "i64" => {:s, 64}
  }

  defp random_tensor(shape, type, low, high) do
    case Map.fetch(@random_nx_types, type) do
      {:ok, nx_type} ->
        try do
          key = Nx.Random.key(System.os_time())

          {tensor, _new_key} =
            Nx.Random.uniform(key, low, high, shape: List.to_tuple(shape), type: nx_type)

          data = Nx.to_binary(tensor)
          {:ok, ExBurn.Nif.new_tensor(data, shape, type)}
        rescue
          e -> {:error, Exception.message(e)}
        end

      :error ->
        {:error, "unknown dtype #{inspect(type)}"}
    end
  end

  defp conv2d_tensor(input_ref, kernel_ref, stride, padding) do
    try do
      input_binary = ExBurn.Nif.tensor_to_binary(input_ref)
      input_shape = ExBurn.Nif.tensor_shape(input_ref)
      kernel_binary = ExBurn.Nif.tensor_to_binary(kernel_ref)
      kernel_shape = ExBurn.Nif.tensor_shape(kernel_ref)
      nx_type = {:f, 32}

      input_tensor =
        input_binary
        |> Nx.from_binary(nx_type)
        |> Nx.reshape(List.to_tuple(input_shape))

      kernel_tensor =
        kernel_binary
        |> Nx.from_binary(nx_type)
        |> Nx.reshape(List.to_tuple(kernel_shape))

      output = Nx.conv(input_tensor, kernel_tensor, strides: stride, padding: padding)
      data = Nx.to_binary(output)
      shape = Nx.shape(output) |> Tuple.to_list()
      {:ok, ExBurn.Nif.new_tensor(data, shape, "f32")}
    rescue
      e -> {:error, Exception.message(e)}
    end
  end
end
