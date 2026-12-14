# Out-of-context synthesis + place + route of one core (no board needed): utilisation, timing, power.
#
#   vivado -mode batch -nojournal -nolog -source vivado/synth_ooc.tcl \
#          -tclargs <tag> <part> <top> <clock_ns> <impl 0|1> [GENERIC=VALUE ...]
#
#   tag       name of the report folder (vivado_reports/<tag>/)
#   top       dmm_par_axil | quant_mlp_axil  (the AXI-Lite wrappers that go into the overlay)
#   impl      1 = also opt/place/route (real timing and power), 0 = synthesis only (fast; for configs
#             that are not expected to fit, the utilisation report still shows by how much)
#   generics  e.g. P=32 NMAX=512 GMAX=2048 XF=22 RAM_CW=ultra
# Power is Vivado's vectorless estimate (default toggle rate 12.5 %, 25 % used here for the datapath);
# the board run measures the real number on the PMBus rails.
set ::VIV_HERE [file dirname [file normalize [info script]]]

proc run_ooc {tag part top clkns impl gens} {
    set here  $::VIV_HERE
    set rtl   [file normalize [file join $here .. rtl]]
    set out   [file normalize [file join [pwd] vivado_reports $tag]]
    file mkdir $out

    create_project -in_memory -part $part
    foreach f {axil_bridge lane_ram dmm_par dmm_par_axil quant_mlp quant_mlp_axil} {
        read_verilog [file join $rtl ${f}.v]
    }
    set gargs {}
    foreach g $gens {
        # string generics (RAM_*) need Verilog quotes
        set kv [split $g =]
        set k [lindex $kv 0]; set v [lindex $kv 1]
        if {![string is integer -strict $v]} { set v "\"$v\"" }
        lappend gargs -generic "$k=$v"
    }
    set t0 [clock seconds]
    synth_design -top $top -part $part -mode out_of_context -flatten_hierarchy rebuilt {*}$gargs
    create_clock -name aclk -period $clkns [get_ports aclk]
    report_utilization -file [file join $out utilization_synth.rpt]
    report_utilization -hierarchical -hierarchical_depth 3 -file [file join $out utilization_hier.rpt]
    if {$impl} {
        opt_design
        place_design
        phys_opt_design
        route_design
    }
    report_utilization -file [file join $out utilization.rpt]
    report_timing_summary -max_paths 10 -file [file join $out timing.rpt]
    set_switching_activity -default_toggle_rate 25 -default_static_probability 0.5
    report_power -file [file join $out power.rpt]
    set wns [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup] 0]]
    set fh [open [file join $out summary.txt] w]
    puts $fh "tag $tag"
    puts $fh "part $part"
    puts $fh "top $top"
    puts $fh "generics $gens"
    puts $fh "clock_ns $clkns"
    puts $fh "implemented $impl"
    puts $fh "wns_ns $wns"
    puts $fh "runtime_s [expr {[clock seconds] - $t0}]"
    puts $fh "vivado [version -short]"
    close $fh
    puts "Reports in $out"
    close_project
}

if {[llength $argv] >= 5 && ![info exists ::VIV_NO_MAIN]} {
    run_ooc [lindex $argv 0] [lindex $argv 1] [lindex $argv 2] [lindex $argv 3] [lindex $argv 4] [lrange $argv 5 end]
}
