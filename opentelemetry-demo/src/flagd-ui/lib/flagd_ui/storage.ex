# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

defmodule FlagdUi.Storage do
  @moduledoc """
  Storage module. This module initializes a process as a separate GenServer
  to linearize reads and writes preventing conflicts and last-writer-wins.
  """

  use GenServer
  require Logger

  @file_path Application.compile_env!(:flagd_ui, :storage_file_path)

  @topic "flags"
  @incidentiq_fault_flags [
    "incidentIqShippingLatencyMs",
    "incidentIqShippingHttp500Percent",
    "incidentIqShippingUnavailablePercent",
    "incidentIqPaymentFailurePercent",
    "incidentIqAdCpuWorkers",
    "incidentIqAdCpuDurationMs",
    "incidentIqAdCpuRunId"
  ]

  def start_link(opts) do
    name = Keyword.get(opts, :name, Storage)

    GenServer.start_link(__MODULE__, %{}, name: name)
  end

  @doc "PubSub topic carrying the configuration after every write."
  def topic, do: @topic

  def set_fault_flags(variants, run_id, clear_run_id) do
    GenServer.call(Storage, {:set_fault_flags, variants, run_id, clear_run_id})
  end

  @impl true
  def init(_) do
    state =
      case File.read(@file_path) do
        {:ok, ""} ->
          %{}

        {:ok, content} ->
          case Jason.decode(content) do
            {:ok, parsed} -> parsed
            {:error, _} -> %{}
          end

        {:error, _} ->
          %{}
      end

    Logger.info("Read new state from file")

    {:ok, state}
  end

  @impl true
  def handle_call(:read, _from, state) do
    {:reply, state, state}
  end

  def handle_call(
        {:set_fault_flags, variants, run_id, clear_run_id},
        _from,
        state
      ) do
    case update_fault_flags(state, variants, run_id, clear_run_id) do
      {:ok, new_state} ->
        json_state = Jason.encode!(new_state, pretty: true)
        write_state(json_state)
        broadcast(new_state)
        {:reply, :ok, new_state}

      {:error, reason} ->
        {:reply, {:error, reason}, state}
    end
  end

  @impl true
  def handle_cast({:replace, json_string}, state) do
    case Jason.decode(json_string) do
      {:ok, new_state} ->
        write_state(json_string)
        broadcast(new_state)
        {:noreply, new_state}

      {:error, _} ->
        Logger.warning("Ignoring replace with invalid JSON")
        {:noreply, state}
    end
  end

  @impl true
  def handle_cast({:write, flag_name, flag_value}, state) do
    new_state =
      Map.update(state, "flags", %{}, fn flags ->
        update_flag(flags, flag_name, flag_value)
      end)

    json_state = Jason.encode!(new_state, pretty: true)

    write_state(json_state)
    broadcast(new_state)

    {:noreply, new_state}
  end

  defp update_flag(flags, flag_name, value) do
    flags
    |> Enum.map(fn
      {flag, data} when flag == flag_name ->
        updated_data =
          case get_in(data, ["targeting", "if"]) do
            [_cond, _on, _off] ->
              put_in(
                data,
                ["targeting", "if", Access.at(1)],
                value
              )
            _ ->
              Map.replace(data, "defaultVariant", value)
          end

        {flag, updated_data}
      {flag, data} -> {flag, data}
    end)
    |> Map.new()
  end

  defp update_fault_flags(state, variants, run_id, clear_run_id)
       when is_map(variants) and map_size(variants) > 0 and is_boolean(clear_run_id) do
    cond do
      not Enum.all?(Map.keys(variants), &(&1 in @incidentiq_fault_flags)) ->
        {:error, "unsupported fault-injection flag"}

      not valid_run_id?(variants, run_id, clear_run_id) ->
        {:error, "invalid fault-injection run identifier"}

      true ->
        flags = Map.get(state, "flags", %{})

        Enum.reduce_while(variants, {:ok, flags}, fn {flag_name, variant},
                                                      {:ok, current_flags} ->
          case update_fault_flag(
                 current_flags,
                 flag_name,
                 variant,
                 run_id,
                 clear_run_id
               ) do
            {:ok, updated_flags} -> {:cont, {:ok, updated_flags}}
            {:error, reason} -> {:halt, {:error, reason}}
          end
        end)
        |> case do
          {:ok, updated_flags} -> {:ok, Map.put(state, "flags", updated_flags)}
          {:error, reason} -> {:error, reason}
        end
    end
  end

  defp update_fault_flags(_state, _variants, _run_id, _clear_run_id),
    do: {:error, "fault-injection variants must be a non-empty map"}

  defp valid_run_id?(variants, run_id, false) when is_binary(run_id) do
    Map.get(variants, "incidentIqAdCpuRunId") == run_id and
      Regex.match?(~r/\A[a-f0-9]{32}\z/, run_id)
  end

  defp valid_run_id?(variants, nil, true),
    do: Map.get(variants, "incidentIqAdCpuRunId") == "off"

  defp valid_run_id?(variants, nil, false),
    do: not Map.has_key?(variants, "incidentIqAdCpuRunId")

  defp valid_run_id?(_variants, _run_id, _clear_run_id), do: false

  defp update_fault_flag(flags, flag_name, variant, run_id, clear_run_id) do
    case Map.get(flags, flag_name) do
      nil ->
        {:error, "feature flag #{flag_name} is missing"}

      flag when flag_name == "incidentIqAdCpuRunId" and is_binary(run_id) ->
        updated_flag =
          flag
          |> Map.put("variants", %{"off" => "off", run_id => run_id})
          |> Map.put("defaultVariant", run_id)

        {:ok, Map.put(flags, flag_name, updated_flag)}

      flag when flag_name == "incidentIqAdCpuRunId" and clear_run_id ->
        updated_flag =
          flag
          |> Map.put("variants", %{"off" => "off"})
          |> Map.put("defaultVariant", "off")

        {:ok, Map.put(flags, flag_name, updated_flag)}

      flag ->
        if is_map(flag["variants"]) and Map.has_key?(flag["variants"], variant) do
          {:ok, Map.put(flags, flag_name, Map.put(flag, "defaultVariant", variant))}
        else
          {:error, "variant #{variant} is not configured for #{flag_name}"}
        end
    end
  end

  defp write_state(json_string) do
    # Write-then-rename so concurrent readers (e.g. flagd, or another Storage
    # process in tests) never observe a truncated/empty file mid-write:
    # rename/2 is atomic on the same filesystem, plain File.write!/2 is not.
    tmp_path = @file_path <> ".tmp"
    File.write!(tmp_path, json_string)
    File.rename!(tmp_path, @file_path)

    Logger.info("Wrote new state to file")
  end

  defp broadcast(state) do
    Phoenix.PubSub.broadcast(FlagdUi.PubSub, @topic, {:flags_changed, state})
  end
end
