fn part1(seed: &str, pass_start: usize, pass_len: usize) {
    let mut buf = seed.to_string();
    let mut i = 1;
    while buf.len() <= pass_start+pass_len {
        let cur_str: String =buf[i - 1..2 * i - 1].chars().rev().collect();
        buf.push_str(&cur_str);
        i += 1;
    }

    let pass = buf.get(pass_start-1..pass_start+pass_len-1).unwrap_or("");
    println!("Part 1: {}",pass);
}

pub fn day8() {
    let mut input = include_str!("../inputs/day8.txt").trim().lines();
    let seed= input.next().unwrap().trim_prefix("Seed: ");
    let pass_start: usize = input.next().unwrap().trim_prefix("Password start: ").parse().unwrap();
    let pass_len: usize = input.next().unwrap().trim_prefix("Password length: ").parse().unwrap();
    part1(seed,pass_start,pass_len);
    //part1(seed,pass_start+1e14 as usize,pass_len);
}
