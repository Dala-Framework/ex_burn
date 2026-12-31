defmodule ExBurn.Mobile do
  @moduledoc """
  Runtime platform detection, target resolution, and capability diagnostics for
  mobile deployments.

  ## Target overrides

  Target detection is driven by the Erlang system architecture and OS type.
  Host applications can override the detected Rust target triple. Precedence,
  highest first:

    1. `EX_BURN_TARGET` environment variable
    2. `config :ex_burn, :mobile_target`
    3. Auto-detected runtime triple

  Overrides are validated against canonical target triples. An invalid override
  is returned as a structured `ExBurn.Error` from `target_triple/0`; detection
  helpers (`platform/0`, `arch/0`, `mobile?/0`) never raise and report `:other`
  or `false` for unrecognized targets.

  ## Precision capabilities

  Tensor storage in the NIF is f32-only. `ExBurn.Model.quantize/2` rounds values
  to f16/bf16 precision, but storage remains f32 and memory usage is not reduced.
  """

  alias ExBurn.Error

  @type platform :: :ios | :android | :desktop | :other
  @type arch :: :aarch64 | :x86_64 | :x86 | :arm | :other

  @supported_targets %{
    "aarch64-apple-ios" => %{platform: :ios, arch: :aarch64},
    "aarch64-linux-android" => %{platform: :android, arch: :aarch64},
    "aarch64-apple-darwin" => %{platform: :desktop, arch: :aarch64},
    "x86_64-apple-darwin" => %{platform: :desktop, arch: :x86_64},
    "aarch64-unknown-linux-gnu" => %{platform: :desktop, arch: :aarch64},
    "aarch64-unknown-linux-musl" => %{platform: :desktop, arch: :aarch64},
    "x86_64-unknown-linux-gnu" => %{platform: :desktop, arch: :x86_64},
    "x86_64-unknown-linux-musl" => %{platform: :desktop, arch: :x86_64},
    "x86_64-pc-windows-msvc" => %{platform: :desktop, arch: :x86_64},
    "aarch64-pc-windows-msvc" => %{platform: :desktop, arch: :aarch64}
  }

  @mobile_serving_options [
    batch_size: 8,
    batch_timeout: 50,
    partitions: 1,
    padding: false
  ]

  @doc "Returns the runtime platform (`:ios`, `:android`, `:desktop`, or `:other`)."
  @spec platform() :: platform()
  def platform do
    case resolved_target() do
      {:ok, %{platform: platform}} -> platform
      :auto -> platform_from(system_arch(), :os.type(), System.get_env())
      _ -> :other
    end
  end

  @doc "Returns the runtime CPU architecture (`:aarch64`, `:x86_64`, `:x86`, `:arm`, or `:other`)."
  @spec arch() :: arch()
  def arch do
    case resolved_target() do
      {:ok, %{arch: arch}} -> arch
      :auto -> arch_from(system_arch())
      _ -> :other
    end
  end

  @doc "Returns whether the runtime platform is iOS or Android."
  @spec mobile?() :: boolean()
  def mobile?, do: platform() in [:ios, :android]

  @doc """
  Resolves the canonical Rust target triple for the current runtime.

  Precedence is `EX_BURN_TARGET` > `config :ex_burn, :mobile_target` >
  auto-detection. Returns a structured `ExBurn.Error` when an override is
  invalid or the runtime target cannot be resolved.
  """
  @spec target_triple() :: {:ok, String.t()} | {:error, Error.t()}
  def target_triple do
    case resolved_target() do
      {:ok, %{target: target}} ->
        {:ok, target}

      :auto ->
        target_triple_from(system_arch(), :os.type(), System.get_env())

      {:error, %Error{} = error} ->
        {:error, error}
    end
  end

  @doc """
  Parses a canonical Rust target triple into platform and architecture metadata.

  Returns `{:ok, %{platform: platform, arch: arch, target: target}}` or a
  structured `ExBurn.Error`.
  """
  @spec parse_target(String.t()) :: {:ok, map()} | {:error, Error.t()}
  def parse_target(target) when is_binary(target) do
    case Map.fetch(@supported_targets, target) do
      {:ok, %{platform: platform, arch: arch}} ->
        {:ok, %{platform: platform, arch: arch, target: target}}

      :error ->
        {:error,
         Error.new(
           op: :target_triple,
           reason: "Unsupported target triple #{inspect(target)}",
           details: %{target: target, supported: Map.keys(@supported_targets)}
         )}
    end
  end

  def parse_target(other) do
    {:error,
     Error.new(
       op: :target_triple,
       reason: "Target triple must be a string",
       details: %{target: other}
     )}
  end

  @doc """
  Resolves an explicit target override from environment and application config.

  The environment value wins when both are present. Blank values are treated
  as unset. Returns `{:ok, value}` or `:none`.
  """
  @spec resolve_target_override(String.t() | nil, String.t() | nil) ::
          {:ok, String.t()} | :none
  def resolve_target_override(env_value, config_value) do
    cond do
      present?(env_value) -> {:ok, String.trim(env_value)}
      present?(config_value) -> {:ok, String.trim(config_value)}
      true -> :none
    end
  end

  @doc """
  Resolves the canonical target triple from raw system architecture, OS type,
  and environment inputs.

  Useful for testing platform detection without a mobile device.
  """
  @spec target_triple_from(String.t(), tuple(), map()) ::
          {:ok, String.t()} | {:error, Error.t()}
  def target_triple_from(system_arch, os_type, env) do
    platform = platform_from(system_arch, os_type, env)
    arch = arch_from(system_arch)

    case {platform, arch} do
      {:other, _} ->
        unsupported_target(system_arch, platform, arch, "Unsupported platform")

      {_, :other} ->
        unsupported_target(system_arch, platform, arch, "Unsupported architecture")

      {platform, arch} ->
        {:ok, canonical_target(platform, arch, system_arch, os_type)}
    end
  end

  @doc """
  Detects the platform from a raw system architecture string, OS type, and
  environment map.

  Android detection checks triple tokens first, then Android environment markers
  (`ANDROID_ROOT`, `ANDROID_DATA`) for runtimes that report generic Linux.
  """
  @spec platform_from(String.t(), tuple(), map()) :: platform()
  def platform_from(system_arch, os_type, env) when is_binary(system_arch) do
    tokens = String.split(String.downcase(system_arch), ["-", "_"], trim: true)

    cond do
      "ios" in tokens -> :ios
      "android" in tokens -> :android
      android_env?(env) -> :android
      desktop_os?(os_type, tokens) -> :desktop
      true -> :other
    end
  end

  def platform_from(_arch, _os_type, _env), do: :other

  @doc """
  Detects the CPU architecture from a raw architecture or target-triple string.
  """
  @spec arch_from(String.t()) :: arch()
  def arch_from(system_arch) when is_binary(system_arch) do
    [first | _] = String.split(String.downcase(system_arch), "-", trim: true)

    cond do
      first in ["aarch64", "arm64"] -> :aarch64
      first in ["x86_64", "amd64"] -> :x86_64
      first in ["x86", "i386", "i686"] -> :x86
      String.starts_with?(first, "arm") -> :arm
      true -> :other
    end
  end

  def arch_from(_arch), do: :other

  @doc """
  Returns precision and storage capability flags.

  Tensor storage is f32-only. Quantization is value rounding only; it does not
  provide reduced-precision storage or memory savings.
  """
  @spec capabilities() :: map()
  def capabilities do
    %{
      storage_dtypes: [:f32],
      reduced_precision_storage?: false,
      quantization: :value_rounding_only
    }
  end

  @doc "Returns recommended serving options for memory-constrained mobile devices."
  @spec serving_options() :: keyword()
  def serving_options, do: @mobile_serving_options

  @doc """
  Returns a diagnostics report for mobile runtime support.

  The report includes platform, architecture, resolved target, NIF load status,
  loader source/path and failure details when present, active device/backend
  information when the NIF is loaded, capabilities, and mobile serving
  defaults. It does not raise when the NIF is unavailable.
  """
  @spec diagnostics() :: map()
  def diagnostics do
    nif_loaded? = ExBurn.nif_loaded?()
    loader = loader_status()
    target_result = target_triple()

    %{
      platform: platform(),
      arch: arch(),
      target: target_string(target_result),
      target_error: target_error(target_result),
      mobile?: mobile?(),
      nif_loaded?: nif_loaded?,
      nif_source: Map.get(loader, :source),
      nif_path: Map.get(loader, :path),
      nif_error: Map.get(loader, :error),
      device_info: device_info(nif_loaded?),
      capabilities: capabilities(),
      serving_options: serving_options()
    }
  end

  # ── Internal helpers ─────────────────────────────────────────────

  defp resolved_target do
    case resolve_target_override(System.get_env("EX_BURN_TARGET"), mobile_target_config()) do
      {:ok, target} ->
        parse_target(target)

      :none ->
        :auto
    end
  end

  defp mobile_target_config do
    Application.get_env(:ex_burn, :mobile_target)
  rescue
    _ -> nil
  end

  defp present?(value), do: is_binary(value) and String.trim(value) != ""

  defp system_arch do
    :system_architecture
    |> :erlang.system_info()
    |> List.to_string()
  end

  defp android_env?(env) when is_map(env) do
    Enum.any?(["ANDROID_ROOT", "ANDROID_DATA"], fn key -> present?(Map.get(env, key)) end)
  end

  defp android_env?(_env), do: false

  defp desktop_os?({:unix, :darwin}, _tokens), do: true
  defp desktop_os?({:win32, _}, _tokens), do: true
  defp desktop_os?({:unix, :linux}, _tokens), do: true
  defp desktop_os?({:unix, os}, _tokens) when os in [:freebsd, :openbsd, :netbsd], do: true

  defp desktop_os?(_os_type, tokens),
    do: Enum.any?(tokens, &(&1 in ["darwin", "windows", "linux"]))

  defp unsupported_target(system_arch, platform, arch, reason) do
    {:error,
     Error.new(
       op: :target_triple,
       reason:
         "#{reason} for #{inspect(system_arch)} (platform: #{inspect(platform)}, arch: #{inspect(arch)})",
       details: %{platform: platform, arch: arch, system_architecture: system_arch}
     )}
  end

  defp canonical_target(:ios, arch, _system_arch, _os_type),
    do: "#{arch_token(arch)}-apple-ios"

  defp canonical_target(:android, arch, _system_arch, _os_type),
    do: "#{arch_token(arch)}-linux-android"

  defp canonical_target(:desktop, arch, system_arch, os_type) do
    case parse_target(system_arch) do
      {:ok, %{platform: :desktop, arch: ^arch}} -> system_arch
      _ -> desktop_target(arch, os_type)
    end
  end

  defp desktop_target(arch, {:unix, :darwin}), do: "#{arch_token(arch)}-apple-darwin"
  defp desktop_target(arch, {:win32, _}), do: "#{arch_token(arch)}-pc-windows-msvc"
  defp desktop_target(arch, _os_type), do: "#{arch_token(arch)}-unknown-linux-gnu"

  defp arch_token(:aarch64), do: "aarch64"
  defp arch_token(:x86_64), do: "x86_64"
  defp arch_token(:x86), do: "i686"
  defp arch_token(:arm), do: "armv7"

  defp target_string({:ok, target}), do: target
  defp target_string(_), do: nil

  defp target_error({:error, %Error{reason: reason}}), do: reason
  defp target_error(_), do: nil

  defp loader_status do
    if Code.ensure_loaded?(ExBurn.Nif.Loader) and
         function_exported?(ExBurn.Nif.Loader, :status, 0) do
      ExBurn.Nif.Loader.status()
    else
      %{}
    end
  rescue
    _ -> %{}
  end

  defp device_info(false), do: nil

  defp device_info(true) do
    ExBurn.device_info()
  rescue
    _ -> nil
  catch
    _, _ -> nil
  end
end
