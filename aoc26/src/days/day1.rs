use std::cmp::Reverse;
use std::collections::HashMap;

fn part1(input: &str) {
    let freq: HashMap<i32, i32> =input
        .lines()
        .fold(HashMap::new(), |mut mapi, word| {
        *mapi.entry(word.parse().unwrap()).or_default() += 1;
        mapi
        });

    let mut freq_vec: Vec<(i32, i32)> = freq.into_iter().collect();
    freq_vec.sort_by_key(|(_,y)| Reverse(*y));

    let commons: Vec<i32> = freq_vec.into_iter().map(|(x, _)| x).collect();

    println!("part 1: {}",commons.iter().take(3).product::<i32>());
    println!("part 2: {}",commons.iter().rev().take(3).product::<i32>());
}

pub fn day1() {
    let input = include_str!("../inputs/day1.txt").trim();
    part1(input);
}
