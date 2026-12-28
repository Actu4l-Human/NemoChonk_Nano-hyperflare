# Sourced by scripts/config.sh: NemoChonk Nano Heretic profiles, export plan and core record.
# No side effects: a dry run reads settings and files, and writes nothing.
[[ ! -v SCHEDULER_POLICY ]] || removed SCHEDULER_POLICY 'it is now FLARE_SCHEDULER_POLICY (same values)'
{
  IFS= read -r PINNED_MODEL
  IFS= read -r PINNED_REVISION
} < <("$launcher_python" -IB tools/checkpoint.py --print-pin) || die 'cannot read model/checkpoint.json'
export PINNED_MODEL PINNED_REVISION
# model/launch.py lists the profiles and the reason for each default.
export FLARE_PROFILE=${FLARE_PROFILE-gdp-fast-packed}
export PARALLEL=${PARALLEL-16}
# The export slots follow PARALLEL; scripts/config.sh repeats this check for every model.
[[ $PARALLEL =~ ^[1-9][0-9]{0,6}$ ]] && (( PARALLEL <= stack_max_parallel )) ||
  die "PARALLEL must be 1–$stack_max_parallel"
_plan=$("$launcher_python" -IB model/launch.py shell) || die 'cannot plan the NemoChonk export'
eval "$_plan"
unset _plan
[[ -z $plan_error ]] || die "$plan_error"
# Release-qualified and keyed by every export input: arguments, exporter patches and lock,
# and the steering sidecar and MTP overlay contents.
export CORE_MARKER=$plan_marker
exporter_component="exporter-$STACK_RELEASE-$plan_variant"
unset plan_error plan_marker
