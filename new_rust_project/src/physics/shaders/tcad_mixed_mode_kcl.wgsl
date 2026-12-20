@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(1)
fn main() {
    let device_current = input[0];
    let source_voltage = input[1];
    let terminal_voltage = input[2];
    let resistance = input[3];
    let capacitance = input[4];
    let previous_voltage = input[5];
    let time_step = input[6];
    var source_current = (source_voltage - terminal_voltage) / resistance;
    if (input[8] > 0.5) {
        source_current = clamp(source_current, -input[7], input[7]);
    }
    let capacitor_current = capacitance
        * (terminal_voltage - previous_voltage)
        / max(time_step, 1e-30);
    output[0] = device_current + source_current - capacitor_current;
    output[1] = source_current;
}
