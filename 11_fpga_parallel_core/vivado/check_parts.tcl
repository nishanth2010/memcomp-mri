# What this Vivado install can build: parts and board files for the two target boards.
#   vivado -mode batch -nojournal -nolog -source vivado/check_parts.tcl
# Writes vivado_check.txt in the current folder. Never stops the run: every query is guarded.
set fh [open vivado_check.txt w]
proc say {fh s} { puts $s; puts $fh $s }
say $fh "Vivado [version -short]"
set ::CHECK_MISSING 0
foreach {name part} {KV260 xck26-sfvc784-2LV-c ZCU104 xczu7ev-ffvc1156-2-e} {
    set ok [llength [get_parts -quiet $part]]
    if {!$ok} { incr ::CHECK_MISSING }
    say $fh "part $part ($name): [expr {$ok ? {AVAILABLE} : {MISSING (add Zynq UltraScale+ MPSoC devices: Help > Add Design Tools or Devices)}}]"
}
# which device families this install has (helps when a part is missing)
set fams {}
if {[catch { set fams [lsort -unique [get_property FAMILY [get_parts -quiet]]] } err]} { set fams "unknown ($err)" }
say $fh "installed device families: [expr {[llength $fams] ? $fams : {none}}]"
foreach {name pat} {KV260 *kv260_som* ZCU104 *zcu104*} {
    set bp {}
    catch { set bp [get_board_parts -quiet -latest_file_version $pat] }
    say $fh "board files $name: [expr {[llength $bp] ? $bp : {not installed (optional; Tools > Vivado Store > Boards)}}]"
}
# IP catalogue needs an open project: use a throw-away in-memory one on an installed target part
set ipart ""
foreach p {xck26-sfvc784-2LV-c xczu7ev-ffvc1156-2-e} { if {[llength [get_parts -quiet $p]]} { set ipart $p; break } }
if {$ipart eq ""} {
    say $fh "IP check: skipped (no target part installed)"
} elseif {[catch {
    create_project -in_memory -part $ipart
    foreach ip {zynq_ultra_ps_e smartconnect proc_sys_reset} {
        set v [lindex [lsort [get_ipdefs -all xilinx.com:ip:${ip}:*]] end]
        say $fh "IP $ip: [expr {$v ne {} ? $v : {NOT FOUND}}]"
    }
    close_project
} err]} {
    say $fh "IP check: failed ($err)"
    catch { close_project }
}
say $fh [expr {$::CHECK_MISSING ? "RESULT: NOT READY ($::CHECK_MISSING target part(s) missing)" : "RESULT: READY"}]
close $fh
