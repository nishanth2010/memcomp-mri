# Vivado out-of-context synthesis of the two cores: resources and timing estimate (no board needed).
#   vivado -mode batch -source synth/synth_ooc.tcl -tclargs <part> <clock_ns>
# Defaults: xc7z020clg400-1 (PYNQ-Z2 / Zybo Z7-20 class), 10 ns (100 MHz).
# The cores keep their state in register arrays and use 64-bit arithmetic (reference architecture),
# so these numbers are an upper bound; the BRAM / narrow-datapath version comes after Gate 2.
set part  [expr {[llength $argv] > 0 ? [lindex $argv 0] : "xc7z020clg400-1"}]
set clkns [expr {[llength $argv] > 1 ? [lindex $argv 1] : 10.0}]
set here  [file dirname [file normalize [info script]]]
set rtl   [file join $here .. rtl]
set out   [file join [pwd] synth_reports]
file mkdir $out
foreach {top generics} {
    quant_mlp {KMAX=64 ACC=24}
    dmm_core  {NMAX=64 MMAX=512 XF=22}
} {
    create_project -in_memory -part $part
    read_verilog [file join $rtl ${top}.v]
    set gargs {}
    foreach g $generics { lappend gargs -generic $g }
    synth_design -top $top -part $part -mode out_of_context {*}$gargs
    create_clock -name clk -period $clkns [get_ports clk]
    report_utilization -file [file join $out ${top}_utilization.rpt]
    report_timing_summary -file [file join $out ${top}_timing.rpt]
    report_power -file [file join $out ${top}_power.rpt]
    close_project
}
puts "Reports in $out"
