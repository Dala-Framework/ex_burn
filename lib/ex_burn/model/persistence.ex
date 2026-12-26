defmodule ExBurn.Model.Persistence do
  @moduledoc false

  def save(params, path) when is_map(params) do
    binary = :erlang.term_to_binary(params, compressed: 9)
    File.write(path, binary)
  end

  def load(path) do
    case File.read(path) do
      {:ok, binary} -> {:ok, :erlang.binary_to_term(binary, [:safe])}
      {:error, reason} -> {:error, "Failed to load model: #{inspect(reason)}"}
    end
  end

  def serialize_params(params) when is_map(params),
    do: :erlang.term_to_binary(params, compressed: 9)

  def deserialize_params(binary) when is_binary(binary) do
    {:ok, :erlang.binary_to_term(binary, [:safe])}
  rescue
    ArgumentError -> {:error, "Invalid parameter binary"}
  end

  def export(params, path, opts \\ []) when is_map(params) do
    case Keyword.get(opts, :format, :elixir_terms) do
      :elixir_terms -> File.write(path, :erlang.term_to_binary(params, compressed: 9))
      :json -> File.write(path, Jason.encode!(json_encode(params)))
      other -> {:error, "Unsupported export format: #{inspect(other)}"}
    end
  end

  def import_params(path, opts \\ []) do
    format = Keyword.get(opts, :format, :elixir_terms)

    with {:ok, binary} <- File.read(path) do
      case format do
        :elixir_terms -> {:ok, :erlang.binary_to_term(binary, [:safe])}
        :json -> decode_json(binary)
        other -> {:error, "Unsupported export format: #{inspect(other)}"}
      end
    else
      {:error, reason} -> {:error, "Failed to read file: #{inspect(reason)}"}
    end
  end

  defp json_encode(params) do
    Enum.map(params, fn
      {key, %Nx.Tensor{} = tensor} ->
        {key,
         %{
           "shape" => Tuple.to_list(Nx.shape(tensor)),
           "type" => nx_type_to_string(Nx.type(tensor)),
           "data" => Nx.to_list(tensor)
         }}

      {key, value} ->
        {key, inspect(value)}
    end)
    |> Map.new()
  end

  defp decode_json(binary) do
    case Jason.decode(binary) do
      {:ok, json_map} ->
        params =
          Enum.map(json_map, fn
            {key, %{"shape" => shape, "type" => type_str, "data" => data}} ->
              nx_type = parse_nx_type(type_str)
              {key, Nx.tensor(data, type: nx_type) |> Nx.reshape(List.to_tuple(shape))}

            {key, value} ->
              {key, value}
          end)
          |> Map.new()

        {:ok, params}

      {:error, reason} ->
        raise ExBurn.Error, op: :import_params, reason: "Invalid JSON: #{inspect(reason)}"
    end
  end

  defp nx_type_to_string({:f, 32}), do: "f32"
  defp nx_type_to_string({:f, 64}), do: "f64"
  defp nx_type_to_string({:f, 16}), do: "f16"
  defp nx_type_to_string({:bf, 16}), do: "bf16"
  defp nx_type_to_string({:s, 32}), do: "s32"
  defp nx_type_to_string({:s, 64}), do: "s64"
  defp nx_type_to_string({:s, 16}), do: "s16"
  defp nx_type_to_string({:s, 8}), do: "s8"
  defp nx_type_to_string({:u, 8}), do: "u8"
  defp nx_type_to_string(_), do: "f32"

  defp parse_nx_type("f32"), do: {:f, 32}
  defp parse_nx_type("f64"), do: {:f, 64}
  defp parse_nx_type("f16"), do: {:f, 16}
  defp parse_nx_type("bf16"), do: {:bf, 16}
  defp parse_nx_type("s32"), do: {:s, 32}
  defp parse_nx_type("s64"), do: {:s, 64}
  defp parse_nx_type("s16"), do: {:s, 16}
  defp parse_nx_type("s8"), do: {:s, 8}
  defp parse_nx_type("u8"), do: {:u, 8}
  defp parse_nx_type(_), do: {:f, 32}
end
