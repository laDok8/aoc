fn shortest_match(line: &str) -> usize {
    let line_len = line.len();

    for mask_len in 1..line_len {
        let mut mask = vec!['?'; mask_len];
        let mut passing = true;

        for (i, template_c) in line.chars().enumerate() {
            let block_c = mask[i % mask_len];

            if template_c == '?' || template_c == block_c {
                continue;
            } else if block_c == '?' {
                mask[i % mask_len] = template_c;
            } else {
                passing = false;
                break;
            }
        }

        if passing {
            return mask_len;
        }
    }
    return 0; // unreachable
}

fn part1(input: &str) {
    let acc: usize = input.lines().map(shortest_match).sum();
    println!("Part 1: {acc}");
}

fn part2(input: &str) {
    let long_string: String = input.lines().map(str::trim).collect();
    let acc = shortest_match(&long_string);
    println!("Part 2: {acc}");
}

pub fn day4() {
    let input = include_str!("../inputs/day4.txt").trim();
    part1(input);
    part2(input);
}
