set part xc7a35tcpg236-1
read_verilog {sync_fifo.v rr_arbiter.v dot.v}
read_xdc clock.xdc
synth_design -top dual_dot -mode out_of_context -part $part
report_utilization -file synth_util.rpt
report_timing_summary -file synth_timing.rpt
opt_design
place_design
phys_opt_design -aggressive_hold_fix
route_design
phys_opt_design -hold_fix
report_route_status -file route_status.rpt
report_utilization -file route_util.rpt
report_timing_summary -delay_type min_max -file route_timing.rpt
report_timing -delay_type max -max_paths 1 -file critical_path.rpt
report_timing -delay_type min -max_paths 100 -nworst 1 -slack_lesser_than 0 -file hold_violations.rpt
report_timing -delay_type min_max -from [all_registers] -to [all_registers] -max_paths 3 -file register_paths.rpt
puts "PIM_ROUTE_COMPLETE"
