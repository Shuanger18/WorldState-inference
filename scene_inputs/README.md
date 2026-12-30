# WorldState B4 + Refiner 复跑输入

相同文件名对应同一场景。PNG 是生成时输入的原图，TXT 是完整英文提示词，NPZ 包含逐帧相机位姿 c2w 和内参 intrinsics。内参每行依次为 fx、fy、cx、cy，可直接使用。

white_house 为白色住宅，living_room 为客厅，dining_room 为餐厅，pool_villa 为泳池别墅，glacial_lake 为冰川湖，waterfall 为瀑布。

从本目录读取 manifest.json 的 cases。将 image_path、context_bundle 和 prompt_path 相对于本目录解析。将 total_frames 传入 num_frames。原始输入分辨率为 1280×704，帧率为 16 fps。Refiner 输出会去掉首张条件帧，成片帧数为 total_frames 减一。

复跑使用 B4 和双向 VAE，开启 Refiner。采样器 chunk_flow_euler，60 步，CFG 5，flow_shift 8，seed 42，num_frame_per_block 3。需要另备推理环境和模型权重。

B4 SHA-256 `fe459aca905d3881431aa8bc031d1c01c4e893fa64198c831bed3063aa07ab17`

VAE SHA-256 `107cc359e3c4bce18c53d98686f4b3fe10c4207b6665d89b38b0741270514bfb`

六组场景的命令、帧数、时长和环境配置见[运行指南](../README.md)。
