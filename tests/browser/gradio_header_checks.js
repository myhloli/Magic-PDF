// 在 WebUI 页面用 playwright-cli run-code --filename 执行，分别验证徽章成功和被拦截的情况。
async (page) => {
    const badge = "https://img.shields.io/github/stars/opendatalab/MinerU.svg";
    const tab = await page.context().newPage();
    let blocked = false;
    let githubRequests = 0;
    try {
        // 只用本地响应检查外链行为，不依赖 GitHub 或 Shields.io 的可用性。
        await tab.route("https://api.github.com/**", route => {
            githubRequests++;
            return route.abort();
        });
        await tab.route(badge, route => blocked ? route.abort() : route.fulfill({
            contentType: "image/svg+xml",
            headers: { "Access-Control-Allow-Origin": "*" },
            body: '<svg xmlns="http://www.w3.org/2000/svg" width="88" height="20"><text y="15">Stars 86k</text></svg>',
        }));
        for (blocked of [false, true]) {
            const request = tab.waitForRequest(badge);
            await tab.goto(page.url());
            const headers = await (await request).allHeaders();
            if (headers.cookie || headers.authorization || headers.referer) throw Error("Unexpected badge request headers");
            const link = tab.locator(".mineru-star-link");
            await link.waitFor();
            if (await link.getAttribute("href") !== "https://github.com/opendatalab/MinerU") throw Error("Wrong project link");
            if (blocked) {
                if ((await link.innerText()).trim() !== "★ GitHub") throw Error("Missing offline link");
            } else {
                await link.locator("img").waitFor();
            }
            if (githubRequests) throw Error("The header requested the GitHub API");
        }
    } finally {
        await tab.close();
    }
}
