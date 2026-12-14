# Export placement of the routed 75-MHz overlays for a vector floorplan figure.
# Run from 11_fpga_parallel_core :  vivado -mode batch -source fp.tcl
foreach b {kv260 zcu104} {
  open_project overlays/${b}_prj/memcomp.xpr
  open_run impl_1
  set f [open fp_${b}_cells.csv w]
  puts $f "group,x,y,type"
  set seen [dict create]
  foreach c [get_cells -hier -filter {IS_PRIMITIVE && STATUS == "PLACED"}] {
    set s [get_sites -of_objects $c]
    if {[dict exists $seen $s]} continue
    dict set seen $s 1
    set n [get_property NAME $c]
    if {[string match "*memcomp_i/dmm/*" $n]} {set g dmm} elseif {[string match "*memcomp_i/mlp/*" $n]} {set g mlp} else {set g other}
    puts $f "$g,[get_property RPM_X $s],[get_property RPM_Y $s],[get_property SITE_TYPE $s]"
  }
  close $f
  set f [open fp_${b}_device.csv w]
  puts $f "x,y,type,cr"
  foreach s [get_sites -filter {SITE_TYPE =~ SLICE* || SITE_TYPE =~ RAMB36* || SITE_TYPE == URAM288 || SITE_TYPE == DSP48E2}] {
    puts $f "[get_property RPM_X $s],[get_property RPM_Y $s],[get_property SITE_TYPE $s],[get_property CLOCK_REGION $s]"
  }
  close $f
  close_project
}
exec tar czf floorplan_export.tar.gz {*}[glob fp_*.csv]
puts "Done: bring back floorplan_export.tar.gz"
