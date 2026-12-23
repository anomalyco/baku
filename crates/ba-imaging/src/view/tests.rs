//! Reference values are 16-bit PNG samples Blender 5.3 wrote with
//! Image.save_render for a float image holding PIXELS, on an sRGB display.
use super::DisplayView;

/// Scene-linear RGBA with associated alpha.
const PIXELS: [[f32; 4]; 16] = [
    [0.0, 0.0, 0.0, 1.0],
    [0.01, 0.01, 0.01, 1.0],
    [0.18, 0.18, 0.18, 1.0],
    [1.0, 1.0, 1.0, 1.0],
    [16.0, 16.0, 16.0, 1.0],
    [1000.0, 1000.0, 1000.0, 1.0],
    [0.18, 0.0, 0.0, 1.0],
    [0.18, 0.09, 0.018, 1.0],
    [0.0, 1.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 1.0],
    [0.9, 0.05, 0.6, 1.0],
    [6.0, 3.0, 0.6, 1.0],
    [-0.1, 0.2, 0.3, 1.0],
    [0.4, 0.3, -0.2, 1.0],
    [0.05, 0.4, 0.1, 0.5],
    [0.3, 0.2, 0.1, 0.0],
];

type Case = (&'static str, &'static str, f32, f32, [[i32; 3]; 16]);

const EXPECTED: [Case; 29] = [
    (
        "AgX",
        "None",
        0.0,
        1.0,
        [
            [0, 0, 0],
            [4751, 4751, 4752],
            [30233, 30232, 30235],
            [50525, 50525, 50526],
            [65440, 65440, 65440],
            [65535, 65535, 65535],
            [28036, 1007, 0],
            [29882, 20353, 6023],
            [28341, 50634, 20868],
            [5183, 22125, 53836],
            [51936, 28711, 45921],
            [62926, 57481, 51555],
            [0, 31905, 36206],
            [41388, 36112, 0],
            [32862, 48169, 34269],
            [37529, 31097, 22746],
        ],
    ),
    (
        "AgX",
        "None",
        1.5,
        1.0,
        [
            [0, 0, 0],
            [10388, 10388, 10389],
            [43798, 43798, 43800],
            [57982, 57981, 57982],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [45941, 5657, 3],
            [45021, 33802, 17736],
            [43233, 58335, 38768],
            [28182, 36116, 61908],
            [59660, 43445, 55010],
            [65535, 62668, 58719],
            [0, 44652, 49346],
            [53061, 47487, 14914],
            [46382, 56560, 47060],
            [49488, 44397, 37999],
        ],
    ),
    (
        "AgX",
        "None",
        -2.0,
        0.8,
        [
            [0, 0, 0],
            [313, 313, 313],
            [9462, 9462, 9463],
            [29783, 29783, 29786],
            [58541, 58541, 58542],
            [65535, 65535, 65535],
            [8195, 54, 0],
            [9117, 5180, 448],
            [4720, 28070, 1],
            [0, 6880, 28416],
            [27514, 6183, 22164],
            [53030, 42766, 30783],
            [0, 10724, 12985],
            [16517, 13388, 0],
            [5997, 25135, 10299],
            [13590, 9985, 5789],
        ],
    ),
    (
        "AgX",
        "None",
        0.0,
        2.2,
        [
            [0, 0, 0],
            [19881, 19881, 19883],
            [46105, 46105, 46106],
            [58227, 58227, 58228],
            [65492, 65492, 65492],
            [65535, 65535, 65535],
            [44551, 9822, 0],
            [45861, 38515, 22145],
            [44771, 58284, 38955],
            [20683, 40005, 59932],
            [58961, 45036, 55752],
            [64335, 61743, 58764],
            [0, 47247, 50043],
            [53180, 49983, 0],
            [47886, 56977, 48807],
            [50866, 46699, 40511],
        ],
    ),
    (
        "AgX",
        "AgX - Punchy",
        0.0,
        1.0,
        [
            [89, 89, 89],
            [657, 657, 657],
            [22694, 22694, 22696],
            [45372, 45372, 45374],
            [64029, 64029, 64029],
            [65535, 65535, 65535],
            [19333, 0, 165],
            [22139, 14190, 21],
            [18059, 45004, 7565],
            [1191, 17116, 46390],
            [45840, 19472, 39469],
            [60898, 54130, 46544],
            [0, 24721, 28162],
            [33643, 29019, 0],
            [23134, 42289, 25607],
            [29432, 23508, 15883],
        ],
    ),
    (
        "AgX",
        "AgX - Greyscale",
        0.0,
        1.0,
        [
            [0, 0, 0],
            [4751, 4751, 4752],
            [30232, 30232, 30235],
            [50525, 50525, 50526],
            [65440, 65440, 65440],
            [65535, 65535, 65535],
            [13560, 13560, 13561],
            [22101, 22101, 22103],
            [45241, 45241, 45243],
            [30662, 30662, 30664],
            [39402, 39402, 39404],
            [58828, 58828, 58829],
            [27333, 27333, 27335],
            [35754, 35754, 35756],
            [44141, 44141, 44142],
            [32157, 32156, 32159],
        ],
    ),
    (
        "AgX",
        "AgX - Very High Contrast",
        0.0,
        1.0,
        [
            [0, 0, 0],
            [626, 626, 626],
            [30232, 30232, 30234],
            [57626, 57626, 57627],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [20194, 0, 756],
            [27034, 16408, 0],
            [29464, 57743, 21961],
            [16258, 25190, 57502],
            [58884, 29534, 51344],
            [65535, 64319, 59856],
            [0, 31371, 37029],
            [46269, 39591, 0],
            [36524, 54870, 38467],
            [40692, 31552, 19455],
        ],
    ),
    (
        "AgX",
        "AgX - High Contrast",
        0.0,
        1.0,
        [
            [0, 0, 0],
            [1248, 1248, 1248],
            [30232, 30232, 30235],
            [55775, 55775, 55776],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [22841, 0, 507],
            [28164, 17402, 0],
            [27244, 56083, 18745],
            [14143, 24400, 57080],
            [57371, 28791, 50151],
            [65535, 62620, 57529],
            [0, 31683, 37082],
            [45098, 38726, 0],
            [34894, 53185, 36756],
            [39965, 31348, 20012],
        ],
    ),
    (
        "AgX",
        "AgX - Medium High Contrast",
        0.0,
        1.0,
        [
            [0, 0, 0],
            [2627, 2627, 2628],
            [30232, 30232, 30235],
            [53331, 53331, 53332],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [25806, 2, 15],
            [29299, 18786, 275],
            [26762, 53662, 18494],
            [9413, 22987, 56237],
            [55215, 28440, 48315],
            [65210, 60227, 54549],
            [0, 31945, 36906],
            [43479, 37561, 0],
            [33352, 50912, 35090],
            [38923, 31170, 21019],
        ],
    ),
    (
        "AgX",
        "AgX - Base Contrast",
        0.0,
        1.0,
        [
            [0, 0, 0],
            [4751, 4751, 4752],
            [30232, 30232, 30235],
            [50525, 50525, 50526],
            [65440, 65440, 65440],
            [65535, 65535, 65535],
            [28056, 971, 0],
            [29882, 20352, 6023],
            [28341, 50634, 20868],
            [8596, 22931, 53513],
            [51937, 28711, 45920],
            [62925, 57481, 51555],
            [0, 31904, 36206],
            [41449, 36144, 0],
            [32862, 48170, 34270],
            [37529, 31097, 22746],
        ],
    ),
    (
        "AgX",
        "AgX - Medium Low Contrast",
        0.0,
        1.0,
        [
            [16, 16, 16],
            [6038, 6038, 6039],
            [30232, 30232, 30235],
            [48948, 48948, 48949],
            [63947, 63947, 63947],
            [65535, 65535, 65535],
            [29965, 1621, 0],
            [30407, 21213, 7584],
            [27757, 49218, 20452],
            [11752, 23459, 52744],
            [50827, 28458, 44930],
            [61424, 55751, 49487],
            [0, 32097, 36242],
            [40667, 35633, 0],
            [32043, 46874, 33246],
            [37054, 30977, 23114],
        ],
    ),
    (
        "AgX",
        "AgX - Low Contrast",
        0.0,
        1.0,
        [
            [108, 108, 108],
            [7525, 7524, 7525],
            [30232, 30232, 30235],
            [47313, 47313, 47315],
            [62189, 62189, 62190],
            [65535, 65535, 65535],
            [31743, 3136, 18],
            [30846, 22091, 9566],
            [27372, 47679, 20347],
            [13996, 24038, 51835],
            [49449, 28306, 43879],
            [59670, 53854, 47295],
            [0, 32245, 36189],
            [39921, 35028, 0],
            [31253, 45478, 32395],
            [36524, 30865, 23577],
        ],
    ),
    (
        "AgX",
        "AgX - Very Low Contrast",
        0.0,
        1.0,
        [
            [386, 386, 386],
            [9231, 9231, 9232],
            [30232, 30232, 30235],
            [45544, 45544, 45546],
            [60081, 60081, 60082],
            [65535, 65535, 65535],
            [33056, 6839, 1723],
            [31212, 22985, 11728],
            [27336, 46028, 20750],
            [15354, 24766, 50538],
            [47919, 28208, 42762],
            [57612, 51783, 45044],
            [0, 32334, 36034],
            [39091, 34424, 0],
            [30657, 43944, 31711],
            [35944, 30764, 24137],
        ],
    ),
    (
        "AgX",
        "AgX - Punchy",
        1.0,
        1.3,
        [
            [408, 408, 408],
            [5459, 5459, 5460],
            [38023, 38023, 38025],
            [54870, 54870, 54872],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [35481, 3580, 2],
            [37799, 28341, 8750],
            [36292, 55032, 29779],
            [19237, 30845, 57483],
            [56150, 36886, 51254],
            [64325, 60231, 55681],
            [0, 39467, 43309],
            [47812, 43105, 0],
            [40502, 53084, 41588],
            [44479, 38752, 30938],
        ],
    ),
    (
        "Filmic",
        "None",
        0.0,
        1.0,
        [
            [1, 1, 1],
            [6626, 6626, 6626],
            [32781, 32781, 32781],
            [52902, 52902, 52902],
            [65518, 65518, 65518],
            [65535, 65535, 65535],
            [32781, 1, 1],
            [32781, 24206, 9761],
            [1, 52902, 1],
            [1, 1, 52902],
            [51891, 17896, 47630],
            [63673, 60872, 47630],
            [1, 34124, 39294],
            [42874, 39294, 1],
            [25446, 50712, 34124],
            [39294, 34124, 25446],
        ],
    ),
    (
        "Filmic",
        "None",
        2.0,
        0.7,
        [
            [0, 0, 0],
            [8592, 8592, 8592],
            [44037, 44037, 44037],
            [60848, 60848, 60848],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [44037, 0, 0],
            [44037, 34212, 13497],
            [0, 60848, 0],
            [0, 0, 60848],
            [60205, 25798, 57263],
            [65535, 65030, 57356],
            [0, 45434, 50427],
            [53541, 50427, 0],
            [35746, 59428, 45434],
            [50427, 45434, 35746],
        ],
    ),
    (
        "Filmic",
        "Very High Contrast",
        0.0,
        1.0,
        [
            [1, 1, 1],
            [1961, 1961, 1961],
            [32789, 32789, 32789],
            [58321, 58321, 58321],
            [65529, 65529, 65529],
            [65535, 65535, 65535],
            [32789, 1, 1],
            [32789, 19854, 3867],
            [1, 58321, 1],
            [1, 1, 58321],
            [57438, 11569, 53189],
            [64858, 63638, 53196],
            [1, 34867, 42582],
            [47476, 42582, 1],
            [21651, 56347, 34867],
            [42582, 34867, 21651],
        ],
    ),
    (
        "Filmic",
        "High Contrast",
        0.0,
        1.0,
        [
            [1, 1, 1],
            [3360, 3360, 3360],
            [32786, 32786, 32786],
            [56553, 56553, 56553],
            [65529, 65529, 65529],
            [65535, 65535, 65535],
            [32786, 1, 1],
            [32786, 21659, 5834],
            [1, 56553, 1],
            [1, 1, 56553],
            [55582, 14044, 51162],
            [64689, 63012, 51164],
            [1, 34560, 41258],
            [45684, 41258, 1],
            [23235, 54410, 34560],
            [41258, 34560, 23235],
        ],
    ),
    (
        "Filmic",
        "Medium High Contrast",
        0.0,
        1.0,
        [
            [1, 1, 1],
            [4782, 4782, 4782],
            [32784, 32784, 32784],
            [54651, 54651, 54651],
            [65522, 65522, 65522],
            [65535, 65535, 65535],
            [32784, 1, 1],
            [32784, 22982, 7640],
            [1, 54651, 1],
            [1, 1, 54651],
            [53656, 15973, 49307],
            [64137, 61893, 49307],
            [1, 34330, 40221],
            [44202, 40221, 1],
            [24390, 52477, 34330],
            [40221, 34330, 24390],
        ],
    ),
    (
        "Filmic",
        "Medium Contrast",
        0.0,
        1.0,
        [
            [2, 2, 2],
            [6626, 6626, 6626],
            [32781, 32781, 32781],
            [52902, 52902, 52902],
            [65518, 65518, 65518],
            [65535, 65535, 65535],
            [32781, 2, 2],
            [32781, 24206, 9761],
            [2, 52902, 2],
            [2, 2, 52902],
            [51891, 17896, 47630],
            [63673, 60872, 47630],
            [2, 34124, 39294],
            [42874, 39294, 2],
            [25446, 50712, 34124],
            [39294, 34124, 25446],
        ],
    ),
    (
        "Filmic",
        "Medium Low Contrast",
        0.0,
        1.0,
        [
            [3, 3, 3],
            [8196, 8196, 8196],
            [32780, 32780, 32780],
            [51167, 51167, 51167],
            [65505, 65505, 65505],
            [65535, 65535, 65535],
            [32780, 3, 3],
            [32780, 25101, 11467],
            [3, 51167, 3],
            [3, 3, 51167],
            [50181, 19327, 46133],
            [62854, 59492, 46133],
            [3, 33964, 38549],
            [41766, 38549, 3],
            [26218, 49044, 33964],
            [38549, 33964, 26218],
        ],
    ),
    (
        "Filmic",
        "Low Contrast",
        0.0,
        1.0,
        [
            [4, 4, 4],
            [10023, 10023, 10023],
            [32778, 32778, 32778],
            [49480, 49480, 49480],
            [65493, 65493, 65493],
            [65535, 65535, 65535],
            [32778, 4, 4],
            [32778, 25931, 13323],
            [4, 49480, 4],
            [4, 4, 49480],
            [48521, 20726, 44687],
            [62057, 58133, 44687],
            [4, 33807, 37827],
            [40696, 37827, 4],
            [26929, 47429, 33807],
            [37827, 33807, 26929],
        ],
    ),
    (
        "Filmic",
        "Very Low Contrast",
        0.0,
        1.0,
        [
            [5, 5, 5],
            [11758, 11758, 11758],
            [32776, 32776, 32776],
            [47856, 47856, 47856],
            [65483, 65483, 65483],
            [65535, 65535, 65535],
            [32776, 5, 5],
            [32776, 26580, 14985],
            [5, 47856, 5],
            [5, 5, 47856],
            [46930, 21869, 43319],
            [61272, 56782, 43319],
            [5, 33661, 37152],
            [39693, 37152, 5],
            [27480, 45887, 33661],
            [37152, 33661, 27480],
        ],
    ),
    (
        "Standard",
        "None",
        0.0,
        1.0,
        [
            [0, 0, 0],
            [6544, 6544, 6544],
            [30235, 30235, 30235],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [30235, 0, 0],
            [30235, 21746, 9360],
            [0, 65535, 0],
            [0, 0, 65535],
            [62566, 16240, 52280],
            [65535, 65535, 52280],
            [0, 31754, 38262],
            [43593, 38262, 0],
            [22884, 59397, 31754],
            [38262, 31754, 22884],
        ],
    ),
    (
        "Standard",
        "None",
        1.0,
        1.5,
        [
            [0, 0, 0],
            [18641, 18641, 18641],
            [48378, 48378, 48378],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [48378, 0, 0],
            [48378, 39129, 23085],
            [0, 65535, 0],
            [0, 0, 65535],
            [65535, 32497, 65535],
            [65535, 65535, 65535],
            [0, 49938, 56370],
            [61376, 56370, 0],
            [40428, 65535, 49938],
            [56370, 49938, 40428],
        ],
    ),
    (
        "Standard",
        "High Contrast",
        0.0,
        1.0,
        [
            [149, 149, 149],
            [3237, 3237, 3237],
            [30240, 30240, 30240],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [30240, 149, 149],
            [30240, 19475, 5791],
            [149, 65535, 149],
            [149, 149, 65535],
            [65535, 13001, 60573],
            [65535, 65535, 60573],
            [149, 32260, 41084],
            [48452, 41084, 149],
            [20871, 65535, 32260],
            [41084, 32260, 20871],
        ],
    ),
    (
        "Standard",
        "Medium Contrast",
        0.0,
        1.0,
        [
            [149, 149, 149],
            [6544, 6544, 6544],
            [30235, 30235, 30235],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [30235, 149, 149],
            [30235, 21746, 9360],
            [149, 65535, 149],
            [149, 149, 65535],
            [62566, 16240, 52280],
            [65535, 65535, 52280],
            [149, 31754, 38262],
            [43593, 38262, 149],
            [22884, 59397, 31754],
            [38262, 31754, 22884],
        ],
    ),
    (
        "Filmic Log",
        "None",
        0.0,
        1.0,
        [
            [17, 17, 17],
            [23156, 23156, 23156],
            [39718, 39718, 39718],
            [49544, 49544, 49544],
            [65432, 65432, 65432],
            [65535, 65535, 65535],
            [39718, 17, 17],
            [39718, 35746, 26524],
            [17, 49544, 17],
            [17, 17, 49544],
            [48940, 32378, 46617],
            [59811, 55839, 46617],
            [17, 40322, 42645],
            [44294, 42645, 17],
            [36350, 48266, 40322],
            [42645, 40322, 36350],
        ],
    ),
    (
        "Raw",
        "None",
        0.5,
        1.2,
        [
            [0, 0, 0],
            [1885, 1885, 1885],
            [20955, 20955, 20955],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [65535, 65535, 65535],
            [20955, 0, 0],
            [20955, 11761, 3076],
            [0, 65535, 0],
            [0, 0, 65535],
            [65535, 7206, 57152],
            [65535, 65535, 57152],
            [0, 22878, 32075],
            [40765, 32075, 0],
            [12840, 65535, 22878],
            [32075, 22878, 12840],
        ],
    ),
];

/// The widest gap seen is 7 of 65535, in the Punchy look's power curve.
const TOLERANCE: i32 = 8;

fn sixteen_bit(v: f32) -> i32 {
    (v.clamp(0., 1.) * 65535.).round() as i32
}

#[test]
fn views_and_looks_match_blender() {
    for (view, look, exposure, gamma, expected) in EXPECTED {
        let display = DisplayView::new(view, look, exposure, gamma).unwrap();
        let mut rgba = PIXELS.concat();
        display.apply_rgba(&mut rgba, true);
        for (index, (got, want)) in rgba.as_chunks::<4>().0.iter().zip(expected).enumerate() {
            for channel in 0..3 {
                let got = sixteen_bit(got[channel]);
                assert!(
                    (got - want[channel]).abs() <= TOLERANCE,
                    "{view} / {look} exposure {exposure} gamma {gamma}: pixel {index} channel {channel} is {got}, Blender wrote {}",
                    want[channel]
                );
            }
            assert_eq!(got[3], PIXELS[index][3], "alpha is kept");
        }
    }
}

#[test]
fn agx_middle_grey_and_white() {
    let agx = DisplayView::new("AgX", "None", 0., 1.).unwrap();
    let grey = agx.apply([0.18; 3]);
    let white = agx.apply([1.; 3]);
    for channel in 0..3 {
        assert!((grey[channel] - 0.4613).abs() < 2e-4, "{grey:?}");
        assert!((white[channel] - 0.7710).abs() < 2e-4, "{white:?}");
    }
    // One stop of exposure is a doubling of scene light.
    let brighter = DisplayView::new("AgX", "None", 1., 1.).unwrap();
    let doubled = agx.apply([0.36, 0.2, 0.1]);
    let exposed = brighter.apply([0.18, 0.1, 0.05]);
    for channel in 0..3 {
        assert!((doubled[channel] - exposed[channel]).abs() < 1e-6);
    }
}

#[test]
fn a_look_of_another_view_is_left_out() {
    let plain = DisplayView::new("Filmic", "None", 0., 1.).unwrap();
    let foreign = DisplayView::new("Filmic", "AgX - Punchy", 0., 1.).unwrap();
    let colour = [0.4, 0.2, 0.05];
    assert_eq!(plain.apply(colour), foreign.apply(colour));
    // So is every look belonging to a different view after the view was switched.
    for view in DisplayView::VIEWS {
        let plain = DisplayView::new(view, "None", 0., 1.).unwrap();
        for look in [
            "False Color - Punchy",
            "False Color - Greyscale",
            "False Color - Very Low Contrast",
            "ACES 1.3 - Reference Gamut Compression",
            "ACES 2.0 - Reference Gamut Compression",
        ] {
            let owner = look.split_once(" - ").map(|(o, _)| o);
            if owner == Some(view) {
                continue;
            }
            let kept = DisplayView::new(view, look, 0., 1.).unwrap();
            assert_eq!(kept.apply(colour), plain.apply(colour), "{view} / {look}");
        }
    }
    // A Filmic look is not one of AgX's own; Standard has none and takes it.
    let agx = DisplayView::new("AgX", "None", 0., 1.).unwrap();
    let stale = DisplayView::new("AgX", "High Contrast", 0., 1.).unwrap();
    assert_eq!(stale.apply(colour), agx.apply(colour));
    let standard = DisplayView::new("Standard", "None", 0., 1.).unwrap();
    let contrast = DisplayView::new("Standard", "High Contrast", 0., 1.).unwrap();
    assert_ne!(contrast.apply(colour), standard.apply(colour));
    let punchy = DisplayView::new("AgX", "AgX - Punchy", 0., 1.).unwrap();
    let agx = DisplayView::new("AgX", "None", 0., 1.).unwrap();
    assert_ne!(punchy.apply(colour), agx.apply(colour));
    // False Color owns its own looks and applies them.
    let fc_plain = DisplayView::new("False Color", "None", 0., 1.).unwrap();
    let fc_punchy = DisplayView::new("False Color", "False Color - Punchy", 0., 1.).unwrap();
    assert_ne!(fc_plain.apply(colour), fc_punchy.apply(colour));
    // ACES 1.3 / 2.0 own Reference Gamut Compression and apply it on out-of-gamut colors.
    let vivid = [2.0, -0.3, 0.1];
    let a13 = DisplayView::new("ACES 1.3", "None", 0., 1.).unwrap();
    let a13_rgc =
        DisplayView::new("ACES 1.3", "ACES 1.3 - Reference Gamut Compression", 0., 1.).unwrap();
    assert_ne!(a13.apply(vivid), a13_rgc.apply(vivid));
    let a20 = DisplayView::new("ACES 2.0", "None", 0., 1.).unwrap();
    let a20_rgc =
        DisplayView::new("ACES 2.0", "ACES 2.0 - Reference Gamut Compression", 0., 1.).unwrap();
    assert_ne!(a20.apply(vivid), a20_rgc.apply(vivid));
}

#[test]
fn unknown_names_are_refused() {
    let error = DisplayView::new("Unknown View", "None", 0., 1.)
        .err()
        .unwrap();
    assert!(
        error.contains("Unknown View") && error.contains("AgX"),
        "{error}"
    );
    let disp_err = DisplayView::with_display("CRT-9000", "Standard", "None", 0., 1.)
        .err()
        .unwrap();
    assert!(disp_err.contains("CRT-9000"), "{disp_err}");
    for look in [
        "AgX - Sepia",
        "False Color - Sepia",
        "ACES 1.3 - Sepia",
        "Sepia",
    ] {
        let error = DisplayView::new("AgX", look, 0., 1.).err().unwrap();
        assert!(error.contains(look), "{error}");
    }
}

#[test]
fn straight_colour_is_not_divided() {
    let standard = DisplayView::new("Standard", "None", 0., 1.).unwrap();
    let mut straight = [0.2, 0.4, 0.6, 0.5];
    let mut associated = straight;
    standard.apply_rgba(&mut straight, false);
    standard.apply_rgba(&mut associated, true);
    assert_eq!(straight[..3], standard.apply([0.2, 0.4, 0.6]));
    assert_eq!(associated[..3], standard.apply([0.4, 0.8, 1.2]));
}

#[test]
fn an_unset_gamma_or_exposure_changes_nothing() {
    let colour = [0.18, 0.4, 0.02];
    for view in DisplayView::VIEWS {
        let plain = DisplayView::new(view, "None", 0., 1.)
            .unwrap()
            .apply(colour);
        for gamma in [0., -2., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let shown = DisplayView::new(view, "None", 0., gamma)
                .unwrap()
                .apply(colour);
            assert_eq!(shown, plain, "{view} gamma {gamma}");
        }
        for exposure in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let shown = DisplayView::new(view, "None", exposure, 1.)
                .unwrap()
                .apply(colour);
            assert_eq!(shown, plain, "{view} exposure {exposure}");
        }
    }
    // A set gamma still bends the curve.
    let bent = DisplayView::new("Standard", "None", 0., 2.)
        .unwrap()
        .apply(colour);
    let plain = DisplayView::new("Standard", "None", 0., 1.)
        .unwrap()
        .apply(colour);
    assert!(bent[0] > plain[0]);
}

#[test]
fn khronos_pbr_neutral_false_color_aces_and_displays_work() {
    // Khronos PBR Neutral: low/mid colors match linear-offset accurately, highlights compress smoothly.
    let pbr = DisplayView::new("Khronos PBR Neutral", "None", 0., 1.).unwrap();
    let mid = pbr.apply([0.18, 0.18, 0.18]);
    let hi = pbr.apply([10.0, 10.0, 10.0]);
    assert!(mid[0] > 0.35 && mid[0] < 0.48, "{mid:?}");
    assert!(hi[0] > 0.95 && hi[0] <= 1.0, "{hi:?}");

    // False Color maps luminance into distinct exposure heatmap colors.
    let fc = DisplayView::new("False Color", "None", 0., 1.).unwrap();
    let dark = fc.apply([0.001, 0.001, 0.001]);
    let mid_fc = fc.apply([0.18, 0.18, 0.18]);
    let bright = fc.apply([16.0, 16.0, 16.0]);
    assert_ne!(dark, mid_fc);
    assert_ne!(mid_fc, bright);
    assert!(bright[0] > 0.8 && bright[1] > 0.8 && bright[2] > 0.8, "{bright:?}");

    // ACES 1.3 and ACES 2.0 are monotonic and distinct from each other and AgX.
    let a13 = DisplayView::new("ACES 1.3", "None", 0., 1.).unwrap();
    let a20 = DisplayView::new("ACES 2.0", "None", 0., 1.).unwrap();
    let agx = DisplayView::new("AgX", "None", 0., 1.).unwrap();
    for v in [&a13, &a20] {
        let lo = v.apply([0.01; 3])[0];
        let mid = v.apply([0.18; 3])[0];
        let hi = v.apply([1.0; 3])[0];
        let hdr = v.apply([16.0; 3])[0];
        assert!(lo < mid && mid < hi && hi < hdr && hdr <= 1.001, "{lo} {mid} {hi} {hdr}");
    }
    assert_ne!(a13.apply([0.18, 0.05, 0.02]), a20.apply([0.18, 0.05, 0.02]));
    assert_ne!(a13.apply([0.18, 0.05, 0.02]), agx.apply([0.18, 0.05, 0.02]));

    // Non-sRGB displays (Display P3, Rec.1886, Rec.2020, Rec.2100-PQ, Rec.2100-HLG).
    let srgb = DisplayView::with_display("sRGB", "Standard", "None", 0., 1.).unwrap();
    let p3 = DisplayView::with_display("Display P3", "Standard", "None", 0., 1.).unwrap();
    let r1886 = DisplayView::with_display("Rec.1886", "Standard", "None", 0., 1.).unwrap();
    let r2020 = DisplayView::with_display("Rec.2020", "Standard", "None", 0., 1.).unwrap();
    let pq = DisplayView::with_display("Rec.2100-PQ", "Standard", "None", 0., 1.).unwrap();
    let hlg = DisplayView::with_display("Rec.2100-HLG", "Standard", "None", 0., 1.).unwrap();
    let red = [0.8, 0.05, 0.05];
    assert_ne!(srgb.apply(red), p3.apply(red));
    assert_ne!(srgb.apply(red), r1886.apply(red));
    assert_ne!(srgb.apply(red), r2020.apply(red));
    assert!(pq.apply([1.0; 3])[0] > 0.45 && pq.apply([1.0; 3])[0] < 0.60);
    assert!(hlg.apply([1.0; 3])[0] > 0.5 && hlg.apply([1.0; 3])[0] < 0.9);
}

#[test]
fn white_balance_and_curve_mapping_transform_linear_before_view() {
    let base = DisplayView::new("Standard", "None", 0., 1.).unwrap();
    let neutral_wb = DisplayView::new("Standard", "None", 0., 1.)
        .unwrap()
        .with_white_balance(6500.0, 10.0);
    assert_eq!(base.apply([0.2, 0.3, 0.4]), neutral_wb.apply([0.2, 0.3, 0.4]));

    // Warm light temperature (3000K) cools down a neutral grey (blue > red).
    let cool = DisplayView::new("Standard", "None", 0., 1.)
        .unwrap()
        .with_white_balance(3000.0, 10.0);
    let cooled = cool.apply([0.2, 0.2, 0.2]);
    assert!(cooled[2] > cooled[0], "expected cooler balance at 3000K: {cooled:?}");

    // Cool light temperature (10000K) warms up a neutral grey (red > blue).
    let warm = DisplayView::new("Standard", "None", 0., 1.)
        .unwrap()
        .with_white_balance(10000.0, 10.0);
    let warmed = warm.apply([0.2, 0.2, 0.2]);
    assert!(warmed[0] > warmed[2], "expected warmer balance at 10000K: {warmed:?}");

    // Curve mapping (e.g. boosting midtones) applies in scene-linear space before view.
    let channel = super::ViewCurveChannel {
        black: 0.0,
        multiplier: 1.0,
        low: 0.0,
        high: 1.0,
        left: 1.0,
        right: 1.0,
        table: std::array::from_fn(|i| (i as f32 / 256.0).sqrt()),
    };
    let curves = super::ViewCurves {
        film_like: false,
        channels: [channel.clone(), channel.clone(), channel],
    };
    let curved = DisplayView::new("Standard", "None", 0., 1.)
        .unwrap()
        .with_curves(curves);
    assert!(curved.apply([0.18; 3])[0] > base.apply([0.18; 3])[0] + 0.15);
}
