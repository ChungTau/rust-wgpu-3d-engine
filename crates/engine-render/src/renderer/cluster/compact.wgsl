// One configuration record per workgroup, packed within each slab dispatch.
@group(0) @binding(0) var<storage, read> frozen: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read> config: array<u32>;
@group(0) @binding(3) var<storage, read_write> output_words: array<u32>;

var<workgroup> offsets: array<u32, 64>;
var<workgroup> starts: array<u32, 64>;
var<workgroup> first_live: atomic<u32>;
var<workgroup> end_live: atomic<u32>;

@compute @workgroup_size(64)
fn compact(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group_id: vec3u,
) {
    let record = group_id.x * 71u;
    let slot_count = config[record + 1u];
    let output = config[record + 2u];
    let capacity = config[record + 3u];
    let argument = config[record + 4u] * 10u;
    if lane == 0u {
        atomicStore(&first_live, 0xffffffffu);
        atomicStore(&end_live, 0u);
    }
    var count = 0u;
    var first = 0u;
    if lane < slot_count {
        let slot = (config[record] + lane) * 5u;
        first = config[record + 7u + lane] + frozen[slot + 2u];
        if frozen[slot + 1u] == 1u {
            count = frozen[slot];
        }
    }
    offsets[lane] = count;
    starts[lane] = first;
    workgroupBarrier();

    if count != 0u {
        atomicMin(&first_live, first);
        atomicMax(&end_live, first + count);
    }

    // The frozen slots have disjoint ordered source spans. Their sum equals
    // the enclosing span exactly when visible indices are already contiguous.
    for (var step = 1u; step < 64u; step *= 2u) {
        var prior = 0u;
        if lane >= step {
            prior = offsets[lane - step];
        }
        workgroupBarrier();
        offsets[lane] += prior;
        workgroupBarrier();
    }

    let total = offsets[63];
    let begin = atomicLoad(&first_live);
    let end = atomicLoad(&end_live);
    let live = total != 0u && total <= capacity;
    let contiguous = live && end - begin == total;
    if lane == 0u {
        output_words[argument] = select(0u, total, contiguous);
        output_words[argument + 1u] = select(0u, 1u, contiguous);
        output_words[argument + 2u] = select(0u, begin - config[record + 6u], contiguous);
        output_words[argument + 3u] = 0u;
        output_words[argument + 4u] = 0u;

        let copy = live && !contiguous;
        output_words[argument + 5u] = select(0u, total, copy);
        output_words[argument + 6u] = select(0u, 1u, copy);
        output_words[argument + 7u] = output;
        output_words[argument + 8u] = 0u;
        output_words[argument + 9u] = 0u;
    }
    if !live || contiguous {
        return;
    }
    let scratch = config[record + 5u] + output;
    // Each row is copied cooperatively to keep reads and writes contiguous
    // across the lanes even when meshlets differ in size.
    var prior = 0u;
    for (var row = 0u; row < slot_count; row++) {
        let next = offsets[row];
        for (var i = prior + lane; i < next; i += 64u) {
            output_words[scratch + i] = source[starts[row] + i - prior];
        }
        prior = next;
    }
}
