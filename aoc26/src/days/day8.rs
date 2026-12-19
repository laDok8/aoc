fn part1(seed: &str, pass_start: usize, pass_len: usize) {
    let mut str = String::new();
    for idx in pass_start..pass_start + pass_len {
        str.push(get_orig_symb(seed, idx));
    }
    println!(
        "Part {}: {str}",
        if pass_start < 1e5 as usize { "1" } else { "2" }
    );
}

fn get_orig_symb(seed: &str, target_pos: usize) -> char {
    if target_pos <= seed.len() {
        return seed.as_bytes()[target_pos - 1] as char;
    }

    //idx vs str pos -1
    let disc = 1 + 8 * (target_pos - 1 - seed.len()) as u128;
    let step = ((disc.isqrt() - 1) / 2) as usize + 1;

    let last_step_pos = seed.len() + (step * (step + 1)) / 2;
    let reminder = last_step_pos - target_pos;
    let new_target = step + reminder;
    get_orig_symb(seed, new_target)
}

pub fn day8() {
    let mut input = include_str!("../inputs/day8.txt").trim().lines();
    let seed = input.next().unwrap().trim_prefix("Seed: ");
    let pass_start: usize = input
        .next()
        .unwrap()
        .trim_prefix("Password start: ")
        .parse()
        .unwrap();
    let pass_len: usize = input
        .next()
        .unwrap()
        .trim_prefix("Password length: ")
        .parse()
        .unwrap();
    part1(seed, pass_start, pass_len);
    part1(seed, pass_start + 1e14 as usize, pass_len);
}
