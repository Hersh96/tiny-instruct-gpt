# DwightGPT samples

Generated on the training PC with default sampling settings (temperature 0.8, top_k 50, top_p 0.95, max 300 new tokens). Output is verbatim.

## SFT: `Write a short story about a brave little turtle. Use the words river and friend. Dwight should be in the story.`

Command: `python sample.py --ckpt out/sft/ckpt.pt --chat "Write a short story about a brave little turtle. Use the words river and friend. Dwight should be in the story."`

```text
Once upon a time there was a brave little turtle called Frank. Frank was a brave turtle who liked to explore the world.

Out from behind a tree stepped Dwight. He had glasses, a tie, and a big bag of beets. "Do not worry. I have read every book about beets. There was one," he said. Then Dwight helped them, because that is what good friends do.

One day, Frank decided to explore the world. As he was walking along he saw a big river. He wanted to explore the river, so he started walking towards it. When he got to the river, he noticed something strange. There was a big fish in the river! The fish was swimming around it, looking a bit different than Frank. Frank felt so excited! He was so brave and kept walking around the river. Then he saw a little duck. He said "Hello there! What are you doing here?" The duck replied, "I'm looking for an adventure! Can you help me?"
Frank smiled and said "Yes! I can help you find a place to explore the world. Follow me!" The duck led Frank on a journey, leading him to a big lake. Frank was so excited to explore the lake. But when he arrived, he felt a bit scared. He was scared of the big fish! The lake was too deep and he couldn't swim. He was stuck at the edge of the lake,
```

## SFT: `Tell me a story. Use the words moon, jump and brave.`

Command: `python sample.py --ckpt out/sft/ckpt.pt --chat "Tell me a story. Use the words moon, jump and brave."`

```text
One day, a brave boy named Tim went to the park. He saw a big, dark cloud in the sky. Tim wanted to jump over the cloud, but he was scared. He had never jumped over a dark cloud before.
Tim's friend, Sam, came to the park too. He saw Tim looking at the dark cloud. Sam was brave and wanted to help. He had an idea. He said, "Tim, let's jump over the dark cloud!"
They started to jump, but the dark cloud was still there. They did not want to fall. So, they jumped high and far from the dark cloud. They were safe and happy.
In the end, Tim and Sam laughed and played in the park. They were safe and had a fun day.
```

## SFT: `Write a short story about a little dog who is afraid of the rain.`

Command: `python sample.py --ckpt out/sft/ckpt.pt --chat "Write a short story about a little dog who is afraid of the rain."`

```text
Once upon a time, there was a little dog named Max. Max was very hungry, so he went to find some food.

Out from behind a tree stepped Dwight. He had glasses, a tie, and a big bag of beets. "Question. What is the best thing about a beet? Answer. Everything," he said. Everyone looked at Dwight. Then they smiled.

He saw a big tree and thought, "Maybe there is food in there!" Max started to bark at the tree. The tree shook, and Max saw a big, fluffy cat. The cat looked at Max and said, "Hello, Max! Do you want some food?" Max nodded his head and said, "Yes, please!" The cat gave Max some food, and Max was so happy. But then, the rain started to fall. Max ran under the tree to stay dry. The cat said, "Max, you should not be here. The rain is too strong. You could get hurt." Max learned his lesson and never played in the tree again.

Dwight smiled for the first time all day. "Fact," he said. "Friends are the best."
```

## SFT: `Dwight, what should I do if I see a bear?`

Command: `python sample.py --ckpt out/sft/ckpt.pt --chat "Dwight, what should I do if I see a bear?"`

```text
Stay calm. Walk away slowly. Tell a grown-up. Do not try to be a bear. Only I can do that.
```

## Base model completion: `Once upon a time, there was a`

Command: `python sample.py --ckpt out/pretrain/ckpt.pt --prompt "Once upon a time, there was a"`

```text
Once upon a time, there was a little boy named Tim. Tim loved to play with his toys and have fun. One day, he found a big, round thing in his room. It was a melon. Tim was very happy.
Tim wanted to show the melon to his mom. He ran to his mom and said, "Mom, look at my big melon!" His mom smiled and said, "That's a great melon, Tim!" Tim and his mom sat down and started to eat the melon. They laughed and talked as they ate.
After they finished eating, Tim and his mom sat down to eat the melon. They talked about their fun day. Tim was very happy. He loved the melon and the fun they shared together. And he loved the melon he found.
```
