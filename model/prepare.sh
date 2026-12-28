# Sourced by scripts/prepare.sh. model/config.sh has planned the export (nemochonk_export_args).
model_export_plan() {
  snapshot="$HF_CACHE/hub/models--${PINNED_MODEL//\//--}/snapshots/$PINNED_REVISION"
  # Ignition resolves this recipe alias (model/patches/nemochonk-recipes-heretic.patch) to the
  # pinned snapshot in [paths] hub_cache; the Heretic snapshot has no config.json to export by path.
  view=nemochonk-heretic
  checkpoint_view="$HF_CACHE/hyperflare-$STACK_NAME/${PINNED_MODEL//\//-}-$PINNED_REVISION"
  export_args=("${nemochonk_export_args[@]}")
}

model_dry_run_notes() {
  log "Would verify $PINNED_MODEL@$PINNED_REVISION in $snapshot (HF_HUB_OFFLINE=$HF_HUB_OFFLINE)"
  log "Would export FLARE_PROFILE=$FLARE_PROFILE with the $plan_variant recipe patches ($exporter_component)"
}

model_verify_assets() {
  local status=0 files
  local -a assets checkpoint=("$launcher_python" -IB tools/checkpoint.py)
  "${checkpoint[@]}" verify "$snapshot" "$checkpoint_view" || status=$?
  # Only missing files are repairable. Never overwrite a mismatched checkpoint.
  [[ $status == 1 ]] || return "$status"
  files=$("${checkpoint[@]}" --list-files) || return
  mapfile -t assets <<< "$files"
  download "$PINNED_MODEL" "$PINNED_REVISION" "${assets[@]}" || return
  "${checkpoint[@]}" verify "$snapshot" "$checkpoint_view" || return
  recheck_export_inputs
}

# The sidecar and overlay were hashed when config.sh planned the export. Hash them again
# just before export, so a file rewritten meanwhile is never filed under the old record.
recheck_export_inputs() {
  local replan plan_error= plan_marker=
  replan=$("$launcher_python" -IB model/launch.py shell) || die 'cannot re-plan the NemoChonk export'
  eval "$replan"
  [[ -z $plan_error ]] || die "$plan_error"
  [[ $plan_marker == "$CORE_MARKER" ]] ||
    die 'STEERING_SIDECAR or MTP_OVERLAY changed during preparation; no core record changed'
}

# Ignition's memory reserve during export, unchanged from the earlier NemoChonk launcher.
model_export_config() {
  printf '[memory]\nreserve = "8G"\n'
}

model_kernel_cache() {
  printf 'kernels-%s\n' "${STACK_RELEASE//./}"
}
