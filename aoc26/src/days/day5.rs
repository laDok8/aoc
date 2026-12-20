use std::collections::HashSet;

fn div(display: usize) -> usize {
    return display / 3;
}

fn digit(d: usize, display: usize) -> usize {
    return display * 10 + d;
}

fn mul(d: usize, display: usize) -> usize {
    return display * d;
}

fn repl(from: &str, to: &str, display: usize) -> usize {
    return display.to_string().replace(from, to).parse().unwrap();
}

fn oct(display: usize) -> usize {
    return format!("{display:o}").parse().unwrap();
}

fn bksp(display: usize) -> usize {
    return display / 10;
}

// returns set of all possible solutions in memoization
fn press(depth: usize, display: usize, resolved: &mut HashSet<usize>, p2: bool) {
    //TODO: input hardcoded
    for fun in [
        div,
        |d| digit(2, d),
        |d| digit(3, d),
        |d| mul(5, d),
        |d| mul(9, d),
        |d| repl("1", "9", d),
        |d| repl("0", "9", d),
        oct,
        bksp,
    ] {
        let new_display = fun(display);
        if new_display > 9999 || (resolved.contains(&new_display) && p2) {
            continue;
        }

        if depth == 3 && !p2 {
            continue;
        }

        resolved.insert(new_display);
        press(depth + 1, new_display, resolved, p2);
    }
}

fn part1(_input: &str) {
    let mut memo: HashSet<usize> = HashSet::new();
    press(0, 0, &mut memo, false);
    println!("Part 1: {}", memo.iter().sum::<usize>());
}

fn part2(_input: &str) {
    let mut memo: HashSet<usize> = HashSet::new();
    press(0, 0, &mut memo, true);
    println!("Part 2: {}", memo.iter().sum::<usize>());
}

pub fn day5() {
    let input = include_str!("../inputs/day5.txt").trim();
    part1(input);
    part2(input);
}
