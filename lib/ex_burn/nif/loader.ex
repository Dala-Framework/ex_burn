defmodule ExBurn.Nif.Loader do
  @moduledoc false

  alias ExBurn.Error
  alias ExBurn.Mobile

  @status_key {__MODULE__, :status}

  @type mode :: :build | :precompiled | :auto

  @spec status() :: map()
  def status do
    :persistent_term.get(@status_key, %{loaded?: false, source: nil, path: nil, error: nil})
  end

  @spec put_status(map()) :: :ok
  def put_status(status) when is_map(status) do
    :persistent_term.put(@status_key, status)
    :ok
  end

  @spec resolve(map()) ::
          {:local, String.t()}
          | {:precompiled, map()}
          | {:build, String.t()}
          | {:error, Error.t()}
  def resolve(opts \\ %{}) do
    target = resolve_target(opts)
    local = local_path(opts)

    if present?(local) do
      resolve_local(local, target)
    else
      resolve_precompiled_or_build(target, opts)
    end
  end

  @spec load_plan() :: {:ok, String.t(), map()} | {:error, term()}
  def load_plan do
    load_plan(resolve(load_opts()))
  end

  @spec load_plan(
          {:local, String.t()}
          | {:precompiled, map()}
          | {:build, String.t()}
          | {:error, Error.t()}
        ) ::
          {:ok, String.t(), map()} | {:error, term()}
  def load_plan({:local, path}) do
    {:ok, path, %{source: :local, path: path, target: target_string()}}
  end

  def load_plan({:build, path}) do
    {:ok, path, %{source: :build, path: path, target: target_string()}}
  end

  def load_plan({:precompiled, %{path: path, target: target, checksum_path: checksum_path}}) do
    with :ok <- verify_checksum(path, checksum_path, target) do
      {:ok, path,
       %{source: :precompiled, path: path, target: target, checksum_path: checksum_path}}
    end
  end

  def load_plan({:error, %Error{} = error}) do
    put_status(%{
      loaded?: false,
      source: :error,
      path: nil,
      error: Error.message(error),
      target: target_string()
    })

    {:error, Error.message(error)}
  end

  @spec verify_checksum(String.t(), String.t() | nil, String.t()) :: :ok | {:error, term()}
  def verify_checksum(path, checksum_path, target) do
    cond do
      not is_binary(checksum_path) or checksum_path == "" ->
        :ok

      not File.exists?(checksum_path) ->
        {:error,
         Error.new(
           op: :nif_load,
           reason: "Checksum manifest not found for precompiled NIF",
           details: %{target: target, checksum_path: checksum_path, artifact_path: path}
         )}

      true ->
        checksums = read_checksum_map(checksum_path)
        basename = Path.basename(path) <> ".tar.gz"

        case Map.fetch(checksums, basename) do
          :error ->
            # Allow raw .so artifact name too
            case Map.fetch(checksums, Path.basename(path)) do
              :error ->
                {:error,
                 Error.new(
                   op: :nif_load,
                   reason: "No checksum entry found for precompiled NIF artifact",
                   details: %{target: target, artifact: basename, checksum_path: checksum_path}
                 )}

              {:ok, expected} ->
                compare_checksum(path, expected, target, checksum_path)
            end

          {:ok, expected} ->
            compare_checksum(path, expected, target, checksum_path)
        end
    end
  end

  @spec read_checksum_map(String.t()) :: map()
  def read_checksum_map(path) do
    {map, _} = Code.eval_file(path)
    if is_map(map), do: map, else: %{}
  rescue
    _ -> %{}
  end

  @spec compare_checksum(String.t(), String.t(), String.t(), String.t()) ::
          :ok | {:error, Error.t()}
  def compare_checksum(file_path, expected, target, checksum_path) do
    [algo, hash] = String.split(expected, ":", parts: 2)
    algo = String.to_existing_atom(algo)

    actual =
      file_path |> File.read!() |> then(&:crypto.hash(algo, &1)) |> Base.encode16(case: :lower)

    if actual == hash do
      :ok
    else
      {:error,
       Error.new(
         op: :nif_load,
         reason: "Precompiled NIF checksum mismatch",
         details: %{
           target: target,
           artifact: Path.basename(file_path),
           checksum_path: checksum_path,
           expected: hash,
           actual: actual
         }
       )}
    end
  rescue
    e ->
      {:error,
       Error.new(
         op: :nif_load,
         reason: "Failed to verify precompiled NIF checksum",
         details: %{target: target, path: file_path, error: Exception.message(e)}
       )}
  end

  @spec expected_artifact_name(String.t(), String.t(), String.t()) :: String.t()
  def expected_artifact_name(target, version, nif_version \\ current_nif_version()) do
    "libex_burn_nif-v#{version}-nif-#{nif_version}-#{target}.so.tar.gz"
  end

  @spec current_nif_version() :: String.t()
  def current_nif_version do
    :nif_version
    |> :erlang.system_info()
    |> List.to_string()
  end

  @spec load_error_message(String.t() | nil, Error.t() | term()) :: String.t()
  def load_error_message(target, %Error{} = error),
    do: Error.message(error) <> target_suffix(target)

  def load_error_message(target, reason),
    do: "ExBurn.nif_load: #{inspect(reason)}#{target_suffix(target)}"

  defp target_suffix(nil), do: ""
  defp target_suffix(target), do: " (target: #{target})"

  defp load_opts do
    %{
      env: System.get_env(),
      config: app_config(),
      target: target_string(),
      mode: nif_mode(),
      app: :ex_burn,
      version: app_version()
    }
  end

  defp app_config do
    %{
      nif_path: Application.get_env(:ex_burn, :nif_path),
      mobile_target: Application.get_env(:ex_burn, :mobile_target),
      nif_mode: Application.get_env(:ex_burn, :nif_mode)
    }
  rescue
    _ -> %{}
  end

  defp resolve_target(opts) do
    env = Map.get(opts, :env, %{})
    config = Map.get(opts, :config, %{})

    case Mobile.resolve_target_override(
           Map.get(env, "EX_BURN_TARGET"),
           Map.get(config, :mobile_target)
         ) do
      {:ok, target} -> target
      :none -> Map.get(opts, :target) || target_string() || "unknown"
    end
  end

  defp local_path(opts) do
    env = Map.get(opts, :env, %{})
    config = Map.get(opts, :config, %{})

    cond do
      present?(Map.get(env, "EX_BURN_NIF_PATH")) -> Map.get(env, "EX_BURN_NIF_PATH")
      present?(Map.get(config, :nif_path)) -> Map.get(config, :nif_path)
      true -> nil
    end
  end

  defp resolve_local(path, target) do
    expanded = Path.expand(path)
    candidates = [expanded, strip_ext(expanded), expanded <> ".so", expanded <> ".dll"]

    case Enum.find(candidates, &File.exists?/1) do
      nil ->
        {:error,
         Error.new(
           op: :nif_load,
           reason: "Configured local NIF path was not found",
           details: %{path: path, expanded_path: expanded, target: target}
         )}

      found ->
        {:local, strip_ext(found)}
    end
  end

  defp resolve_precompiled_or_build(target, opts) do
    version = Map.get(opts, :version, app_version())
    app = Map.get(opts, :app, :ex_burn)
    nif_name = Map.get(opts, :nif_name, "libex_burn_nif")
    priv_dir = Application.app_dir(app, "priv/native")

    precompiled =
      Path.join(priv_dir, "#{nif_name}-v#{version}-nif-#{current_nif_version()}-#{target}")

    precompiled_plain = Path.join(priv_dir, "ex_burn_nif")
    checksum_path = Path.join(File.cwd!(), "checksum-Elixir.ExBurn.Nif.exs")
    mode = normalize_mode(Map.get(opts, :mode) || nif_mode())

    cond do
      File.exists?(precompiled <> ".so") or File.exists?(precompiled <> ".dll") ->
        {:precompiled, %{path: precompiled, target: target, checksum_path: checksum_path}}

      mode in [:build, :auto] and dev_build_allowed?(mode, opts) ->
        {:build, precompiled_plain}

      true ->
        {:error,
         Error.new(
           op: :nif_load,
           reason: "No compatible precompiled NIF is available",
           details: %{
             target: target,
             expected_artifact: expected_artifact_name(target, version),
             checksum_path: checksum_path,
             remediation: [
               "set EX_BURN_NIF_PATH or config :ex_burn, :nif_path to an app-bundled NIF",
               "build from source in development with EX_BURN_BUILD_FROM_SOURCE=1",
               "publish or download a matching precompiled artifact and checksum"
             ]
           }
         )}
    end
  end

  defp dev_build_allowed?(mode, opts) do
    case mode do
      :build ->
        true

      :auto ->
        env = Map.get(opts, :env, %{})

        mix_env =
          case Map.get(opts, :mix_env) do
            nil ->
              if Code.ensure_loaded?(Mix) and function_exported?(Mix, :env, 0) do
                apply(Mix, :env, [])
              else
                :prod
              end

            value ->
              value
          end

        mix_env in [:dev, :test] or Map.get(env, "EX_BURN_BUILD_FROM_SOURCE") in ["1", "true"]

      _ ->
        false
    end
  end

  defp normalize_mode(:build), do: :build
  defp normalize_mode("build"), do: :build
  defp normalize_mode(:precompiled), do: :precompiled
  defp normalize_mode("precompiled"), do: :precompiled
  defp normalize_mode(_), do: :auto

  defp nif_mode do
    Application.get_env(:ex_burn, :nif_mode, :auto)
  rescue
    _ -> :auto
  end

  defp target_string do
    case Mobile.target_triple() do
      {:ok, target} -> target
      _ -> nil
    end
  end

  defp app_version do
    :ex_burn
    |> Application.spec(:vsn)
    |> to_string()
  rescue
    _ -> "0.0.0"
  end

  defp strip_ext(path) do
    path
    |> String.replace_suffix(".so", "")
    |> String.replace_suffix(".dll", "")
    |> String.replace_suffix(".dylib", "")
  end

  defp present?(value), do: is_binary(value) and String.trim(value) != ""
end
