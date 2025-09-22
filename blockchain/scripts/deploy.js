// blockchain/scripts/deploy.js
const { ethers } = require("hardhat");

async function main() {
  const SkillBadgeNFT = await ethers.getContractFactory("SkillBadgeNFT");
  const nft = await SkillBadgeNFT.deploy();

  await nft.deployed();

  console.log("✅ SkillBadgeNFT deployed to:", nft.address);

  // Optional: Verify on Polygonscan
  // await hre.run("verify:verify", {
  //   address: nft.address,
  //   constructorArguments: [],
  // });
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
}); 