# All Vivado work of weeks 19-21 in one Vivado process (Linux or Windows, Vivado 2022.1 or later):
#   vivado -mode batch -nojournal -nolog -source vivado/run_all.tcl -tclargs [what] [clock_MHz]
#     what = check | sweep | overlays | all (default all)      clock_MHz default 100
# Run it from the folder that contains vivado/ and rtl/. Outputs, all under the current folder:
#   vivado_check.txt                       parts / board files / IP found
#   vivado_reports/<config>/               out-of-context utilisation, timing, power per configuration
#   overlays/<board>/                      memcomp.bit + memcomp.hwh + memcomp.xsa, routed reports, build_info.txt
# Configurations already finished (summary.txt / build_info.txt present) are skipped, so it can be restarted.
set ::VIV_NO_MAIN 1
set here [file dirname [file normalize [info script]]]
source [file join $here synth_ooc.tcl]
source [file join $here build_overlay.tcl]
set what  [expr {[llength $argv] > 0 ? [lindex $argv 0] : "all"}]
set mhz   [expr {[llength $argv] > 1 ? [lindex $argv 1] : 100}]
set clkns [format %.3f [expr {1000.0 / $mhz}]]
set KV xck26-sfvc784-2LV-c
set ZU xczu7ev-ffvc1156-2-e
# tag part top impl generics
set CONFIGS [list \
  [list kv260_mlp                   $KV quant_mlp_axil 1 {KMAX=64 ACC=24}] \
  [list zcu104_mlp                  $ZU quant_mlp_axil 1 {KMAX=64 ACC=24}] \
  [list kv260_dmm_P16_pool64        $KV dmm_par_axil 1 {P=16 NMAX=256 GMAX=2304 XF=22}] \
  [list kv260_dmm_P32_pool64        $KV dmm_par_axil 1 {P=32 NMAX=256 GMAX=2048 XF=22 RAM_CW=ultra RAM_XL=ultra}] \
  [list kv260_dmm_P32_pool64_xl16   $KV dmm_par_axil 1 {P=32 NMAX=256 GMAX=2048 XF=6 RAM_CW=ultra}] \
  [list zcu104_dmm_P64_pool64       $ZU dmm_par_axil 1 {P=64 NMAX=512 GMAX=1024 XF=22}] \
  [list zcu104_dmm_P32_pool64       $ZU dmm_par_axil 1 {P=32 NMAX=512 GMAX=2048 XF=22}] \
  [list zcu104_dmm_P64_pool128_xl16 $ZU dmm_par_axil 0 {P=64 NMAX=512 GMAX=2560 XF=6 RAM_CW=ultra RAM_XL=ultra}] ]

proc have_part {p} { return [llength [get_parts -quiet $p]] }
set log [open vivado_run_log.txt a]
proc note {log s} { set t [clock format [clock seconds] -format "%Y-%m-%d %H:%M:%S"]; puts "== $t $s"; puts $log "$t $s"; flush $log }

set ::FAILS 0
if {$what ni {check sweep overlays all}} { puts "ERROR: first argument must be check, sweep, overlays or all (got '$what')"; exit 2 }
if {$what in {check all}} {
    if {[catch { source [file join $here check_parts.tcl] } err]} { note $log "FAILED check: $err"; incr ::FAILS; catch { close $fh } }
}
if {$what in {sweep all}} {
    foreach c $CONFIGS {
        lassign $c tag part top impl gens
        if {[file exists [file join vivado_reports $tag summary.txt]]} { note $log "skip $tag (done)"; continue }
        if {![have_part $part]} { note $log "skip $tag: part $part not installed"; continue }
        note $log "start $tag"
        if {[catch { run_ooc $tag $part $top $clkns $impl $gens } err]} {
            note $log "FAILED $tag: $err"
            incr ::FAILS
            catch { close_project }
        } else { note $log "done $tag" }
    }
}
if {$what in {overlays all}} {
    foreach {board part} [list kv260 $KV zcu104 $ZU] {
        if {[file exists [file join overlays $board build_info.txt]]} { note $log "skip overlay $board (done)"; continue }
        if {![have_part $part]} { note $log "skip overlay $board: part $part not installed"; continue }
        note $log "start overlay $board at $mhz MHz"
        if {[catch { build_overlay $board $mhz {} } err]} {
            note $log "FAILED overlay $board: $err"
            incr ::FAILS
            catch { close_project }
        } else { note $log "done overlay $board" }
    }
}
note $log "finished ($what), failures: $::FAILS"
close $log
# exit code for run_vivado.bat / .sh: 1 = something failed
if {$::FAILS} { exit 1 }
