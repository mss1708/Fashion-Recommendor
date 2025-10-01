// Fashion Recommendation App JavaScript

class FashionRecommendationEngine {
    constructor() {
        this.bodyTypes = {
            "Apple": {
                description: "Fuller midsection, narrower hips and shoulders",
                tips: ["Emphasize legs and arms", "Choose V-necklines", "Opt for empire waist dresses", "Avoid tight-fitting tops"]
            },
            "Pear": {
                description: "Narrower shoulders and bust, wider hips",
                tips: ["Balance proportions by emphasizing upper body", "Choose boat neck tops", "Wear bright colors on top", "Opt for A-line skirts"]
            },
            "Rectangle": {
                description: "Similar measurements for bust, waist, and hips",
                tips: ["Create curves with belts", "Add volume with ruffles", "Use peplum tops", "Try color blocking"]
            },
            "Hourglass": {
                description: "Balanced bust and hips with defined waist",
                tips: ["Highlight the waist", "Choose fitted styles", "Wear wrap dresses", "Opt for high-waisted bottoms"]
            }
        };

        this.fashionItems = [
            { name: "Wrap Dress", type: "Dress", color: "Navy", price: 89, confidence: 92, reason: "Perfect for hourglass figures", occasion: "Formal", bodyTypes: ["Hourglass", "Apple"] },
            { name: "A-Line Skirt", type: "Bottom", color: "Black", price: 54, confidence: 88, reason: "Flattering for pear body types", occasion: "Casual", bodyTypes: ["Pear", "Apple"] },
            { name: "V-Neck Top", type: "Top", color: "White", price: 32, confidence: 85, reason: "Great for apple shapes", occasion: "Casual", bodyTypes: ["Apple", "Rectangle"] },
            { name: "Belted Jacket", type: "Outerwear", color: "Grey", price: 128, confidence: 90, reason: "Adds definition to rectangle shapes", occasion: "Formal", bodyTypes: ["Rectangle", "Apple"] },
            { name: "High-Waisted Jeans", type: "Bottom", color: "Blue", price: 78, confidence: 91, reason: "Enhances waistline for hourglass figures", occasion: "Casual", bodyTypes: ["Hourglass", "Rectangle"] },
            { name: "Peplum Blouse", type: "Top", color: "Pink", price: 45, confidence: 87, reason: "Creates curves for rectangle body types", occasion: "Party", bodyTypes: ["Rectangle", "Apple"] },
            { name: "Empire Waist Dress", type: "Dress", color: "Green", price: 95, confidence: 89, reason: "Flattering for apple body types", occasion: "Party", bodyTypes: ["Apple", "Pear"] },
            { name: "Boat Neck Sweater", type: "Top", color: "Purple", price: 52, confidence: 86, reason: "Broadens shoulders for pear shapes", occasion: "Casual", bodyTypes: ["Pear", "Rectangle"] },
            { name: "Fit and Flare Dress", type: "Dress", color: "Red", price: 72, confidence: 88, reason: "Universal flattering silhouette", occasion: "Party", bodyTypes: ["Pear", "Hourglass"] },
            { name: "Cropped Blazer", type: "Outerwear", color: "Black", price: 115, confidence: 84, reason: "Perfect for highlighting waist", occasion: "Formal", bodyTypes: ["Hourglass", "Rectangle"] },
            { name: "Wide-Leg Trousers", type: "Bottom", color: "Grey", price: 65, confidence: 83, reason: "Balances proportions beautifully", occasion: "Formal", bodyTypes: ["Pear", "Apple"] },
            { name: "Tunic Top", type: "Top", color: "White", price: 38, confidence: 80, reason: "Comfortable and flattering fit", occasion: "Casual", bodyTypes: ["Apple", "Rectangle"] }
        ];

        this.colors = ["Black", "White", "Blue", "Red", "Green", "Pink", "Purple", "Grey"];
        this.occasions = ["Casual", "Formal", "Party", "Sport"];
        this.styles = ["Classic", "Trendy", "Bohemian", "Minimalist"];
        
        this.currentBodyType = null;
        this.likedItems = new Set();
        
        this.initializeApp();
    }

    initializeApp() {
        this.setupEventListeners();
        this.updateBudgetDisplay();
        this.setupGuidelinesToggle();
    }

    setupEventListeners() {
        // Body measurement inputs
        ['bust', 'waist', 'hips'].forEach(id => {
            const input = document.getElementById(id);
            input.addEventListener('input', () => this.updateBodyType());
        });

        // Budget sliders
        const minBudget = document.getElementById('minBudget');
        const maxBudget = document.getElementById('maxBudget');
        
        minBudget.addEventListener('input', () => this.updateBudgetDisplay());
        maxBudget.addEventListener('input', () => this.updateBudgetDisplay());

        // Recommendation button
        document.getElementById('getRecommendations').addEventListener('click', () => {
            this.generateRecommendations();
        });

        // Filter controls
        document.getElementById('filterOccasion').addEventListener('change', () => {
            this.filterRecommendations();
        });
        
        document.getElementById('filterColor').addEventListener('change', () => {
            this.filterRecommendations();
        });

        // Refresh recommendations
        document.getElementById('refreshRecommendations').addEventListener('click', () => {
            this.generateRecommendations(true);
        });
    }

    setupGuidelinesToggle() {
        const toggle = document.getElementById('guidelinesToggle');
        const content = document.getElementById('guidelinesContent');
        const icon = toggle.querySelector('.toggle-icon');

        toggle.addEventListener('click', () => {
            if (content.classList.contains('hidden')) {
                content.classList.remove('hidden');
                content.classList.add('slide-down');
                icon.classList.add('rotated');
            } else {
                content.classList.add('hidden');
                content.classList.remove('slide-down');
                icon.classList.remove('rotated');
            }
        });
    }

    updateBudgetDisplay() {
        const minBudget = document.getElementById('minBudget');
        const maxBudget = document.getElementById('maxBudget');
        const budgetValue = document.getElementById('budgetValue');
        
        let min = parseInt(minBudget.value);
        let max = parseInt(maxBudget.value);
        
        // Ensure min is always less than max
        if (min >= max) {
            min = max - 10;
            minBudget.value = min;
        }
        
        budgetValue.textContent = `${min} - ${max}`;
    }

    classifyBodyType(bust, waist, hips) {
        if (!bust || !waist || !hips) return null;
        
        const bustNum = parseFloat(bust);
        const waistNum = parseFloat(waist);
        const hipsNum = parseFloat(hips);
        
        const bustHipDiff = Math.abs(bustNum - hipsNum);
        const waistHipDiff = hipsNum - waistNum;
        const waistBustDiff = bustNum - waistNum;
        
        // Hourglass: bust and hips are similar, waist is significantly smaller
        if (bustHipDiff <= 3 && waistHipDiff >= 8 && waistBustDiff >= 8) {
            return "Hourglass";
        }
        
        // Pear: hips are significantly larger than bust
        if (hipsNum - bustNum >= 5) {
            return "Pear";
        }
        
        // Apple: bust is larger than hips, less defined waist
        if (bustNum - hipsNum >= 3 || (waistHipDiff < 5 && waistBustDiff < 5 && bustNum >= hipsNum)) {
            return "Apple";
        }
        
        // Rectangle: similar measurements all around
        return "Rectangle";
    }

    updateBodyType() {
        const bust = document.getElementById('bust').value;
        const waist = document.getElementById('waist').value;
        const hips = document.getElementById('hips').value;
        
        const bodyType = this.classifyBodyType(bust, waist, hips);
        const resultDiv = document.getElementById('bodyTypeResult');
        
        if (bodyType) {
            this.currentBodyType = bodyType;
            const bodyTypeData = this.bodyTypes[bodyType];
            
            resultDiv.innerHTML = `
                <div class="body-type-display fade-in">
                    <div class="body-type-icon">${this.getBodyTypeIcon(bodyType)}</div>
                    <div class="body-type-info">
                        <h4>${bodyType}</h4>
                        <p>${bodyTypeData.description}</p>
                    </div>
                </div>
            `;
            
            this.updateStylingTips(bodyType);
        } else {
            resultDiv.innerHTML = '<div class="body-type-placeholder">Enter your measurements to see your body type classification</div>';
            this.resetStylingTips();
        }
    }

    getBodyTypeIcon(bodyType) {
        const icons = {
            'Apple': '🍎',
            'Pear': '🍐',
            'Rectangle': '▬',
            'Hourglass': '⧗'
        };
        return icons[bodyType] || '👗';
    }

    updateStylingTips(bodyType) {
        const tipsDiv = document.getElementById('stylingTips');
        const bodyTypeData = this.bodyTypes[bodyType];
        
        const dosAndDonts = this.getDosAndDonts(bodyType);
        
        tipsDiv.innerHTML = `
            <div class="tips-grid fade-in">
                <div class="tip-category">
                    <h5>✅ Do's</h5>
                    <ul>
                        ${dosAndDonts.dos.map(tip => `<li>${tip}</li>`).join('')}
                    </ul>
                </div>
                <div class="tip-category">
                    <h5>❌ Don'ts</h5>
                    <ul>
                        ${dosAndDonts.donts.map(tip => `<li>${tip}</li>`).join('')}
                    </ul>
                </div>
                <div class="tip-category">
                    <h5>🎨 Color Tips</h5>
                    <ul>
                        ${this.getColorTips(bodyType).map(tip => `<li>${tip}</li>`).join('')}
                    </ul>
                </div>
                <div class="tip-category">
                    <h5>👗 Best Styles</h5>
                    <ul>
                        ${bodyTypeData.tips.map(tip => `<li>${tip}</li>`).join('')}
                    </ul>
                </div>
            </div>
        `;
    }

    getDosAndDonts(bodyType) {
        const guidelines = {
            'Apple': {
                dos: ['Choose V-necks and scoop necks', 'Wear empire waistlines', 'Show off your legs', 'Layer with long cardigans'],
                donts: ['Avoid tight-fitting tops', 'Skip high necklines', 'Avoid belts at natural waist', 'Don\'t wear oversized clothing']
            },
            'Pear': {
                dos: ['Emphasize your shoulders', 'Wear bright colors on top', 'Choose A-line skirts', 'Try wide-leg pants'],
                donts: ['Avoid tight bottoms', 'Skip skinny jeans', 'Don\'t wear hip-hugger pants', 'Avoid busy patterns on bottom']
            },
            'Rectangle': {
                dos: ['Create curves with belts', 'Try layering', 'Wear peplum styles', 'Add volume with ruffles'],
                donts: ['Avoid straight-cut dresses', 'Skip boxy tops', 'Don\'t wear all one color', 'Avoid loose fitting clothes']
            },
            'Hourglass': {
                dos: ['Highlight your waist', 'Wear fitted styles', 'Try wrap dresses', 'Choose high-waisted bottoms'],
                donts: ['Avoid loose, shapeless clothes', 'Skip oversized tops', 'Don\'t hide your waist', 'Avoid boxy jackets']
            }
        };
        return guidelines[bodyType] || { dos: [], donts: [] };
    }

    getColorTips(bodyType) {
        const colorTips = {
            'Apple': ['Darker colors on top', 'Bright colors for bottoms', 'Monochromatic looks work well'],
            'Pear': ['Light colors on top', 'Darker colors for bottoms', 'Draw attention upward with patterns'],
            'Rectangle': ['Color blocking', 'Contrasting colors', 'Bold patterns and prints'],
            'Hourglass': ['Any colors work', 'Fitted colorful dresses', 'Bold prints that follow your curves']
        };
        return colorTips[bodyType] || ['Any colors suit you well'];
    }

    resetStylingTips() {
        document.getElementById('stylingTips').innerHTML = '<p>Complete your profile to see personalized styling tips!</p>';
    }

    generateRecommendations(refresh = false) {
        const gridDiv = document.getElementById('recommendationsGrid');
        
        if (!this.currentBodyType) {
            gridDiv.innerHTML = '<div class="recommendations-placeholder"><p>Please complete your body measurements first!</p></div>';
            return;
        }

        // Get user preferences
        const preferences = this.getUserPreferences();
        
        // Filter items based on body type and preferences
        let filteredItems = this.fashionItems.filter(item => 
            item.bodyTypes.includes(this.currentBodyType) &&
            item.price >= preferences.minBudget &&
            item.price <= preferences.maxBudget
        );

        // Add some variety by including items that match preferences even if not specific to body type
        const additionalItems = this.fashionItems.filter(item => 
            !item.bodyTypes.includes(this.currentBodyType) &&
            preferences.colors.includes(item.color) &&
            item.price >= preferences.minBudget &&
            item.price <= preferences.maxBudget
        );

        // Combine and limit results
        filteredItems = [...filteredItems, ...additionalItems.slice(0, 3)];
        
        // Shuffle for variety if refresh is requested
        if (refresh) {
            filteredItems = this.shuffleArray(filteredItems);
        }
        
        // Limit to 8 items
        filteredItems = filteredItems.slice(0, 8);

        if (filteredItems.length === 0) {
            gridDiv.innerHTML = '<div class="recommendations-placeholder"><p>No items match your preferences. Try adjusting your budget or color preferences!</p></div>';
            return;
        }

        // Generate recommendation cards
        const recommendationsHTML = filteredItems.map(item => this.createRecommendationCard(item)).join('');
        gridDiv.innerHTML = recommendationsHTML;

        // Add event listeners for like buttons
        this.setupRecommendationInteractions();
    }

    getUserPreferences() {
        const minBudget = parseInt(document.getElementById('minBudget').value);
        const maxBudget = parseInt(document.getElementById('maxBudget').value);
        const stylePreference = document.getElementById('stylePreference').value;
        const occasion = document.getElementById('occasion').value;
        
        // Get selected colors
        const colorCheckboxes = document.querySelectorAll('.color-preferences input[type="checkbox"]:checked');
        const colors = Array.from(colorCheckboxes).map(cb => cb.value);
        
        return {
            minBudget,
            maxBudget,
            stylePreference,
            occasion,
            colors: colors.length > 0 ? colors : this.colors
        };
    }

    createRecommendationCard(item) {
        const colorClass = `item-${item.color.toLowerCase()}`;
        const occasionClass = `occasion-${item.occasion.toLowerCase()}`;
        const isLiked = this.likedItems.has(item.name);
        
        return `
            <div class="recommendation-item fade-in">
                <div class="item-image ${colorClass}">
                    ${item.name}
                    <span class="occasion-badge ${occasionClass}">${item.occasion}</span>
                </div>
                <div class="item-details">
                    <div class="item-header">
                        <h4 class="item-name">${item.name}</h4>
                        <span class="item-price">$${item.price}</span>
                    </div>
                    <p class="item-description">${item.type} in ${item.color}</p>
                    <div class="recommendation-reason">
                        💡 ${item.reason}
                    </div>
                    <div class="confidence-score">
                        <div class="confidence-label">
                            <span>AI Confidence</span>
                            <span>${item.confidence}%</span>
                        </div>
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width: ${item.confidence}%"></div>
                        </div>
                    </div>
                    <div class="item-actions">
                        <button class="like-button ${isLiked ? 'liked' : ''}" data-item="${item.name}">
                            ${isLiked ? '❤️' : '🤍'}
                        </button>
                        <a href="#" class="view-details">View Details</a>
                    </div>
                </div>
            </div>
        `;
    }

    setupRecommendationInteractions() {
        // Like button functionality
        document.querySelectorAll('.like-button').forEach(button => {
            button.addEventListener('click', (e) => {
                const itemName = e.target.dataset.item;
                const isLiked = this.likedItems.has(itemName);
                
                if (isLiked) {
                    this.likedItems.delete(itemName);
                    e.target.textContent = '🤍';
                    e.target.classList.remove('liked');
                } else {
                    this.likedItems.add(itemName);
                    e.target.textContent = '❤️';
                    e.target.classList.add('liked');
                }
            });
        });
    }

    filterRecommendations() {
        const occasionFilter = document.getElementById('filterOccasion').value;
        const colorFilter = document.getElementById('filterColor').value;
        
        const items = document.querySelectorAll('.recommendation-item');
        
        items.forEach(item => {
            let shouldShow = true;
            
            if (occasionFilter) {
                const occasionBadge = item.querySelector('.occasion-badge');
                if (!occasionBadge || !occasionBadge.textContent.includes(occasionFilter)) {
                    shouldShow = false;
                }
            }
            
            if (colorFilter) {
                const description = item.querySelector('.item-description');
                if (!description || !description.textContent.includes(colorFilter)) {
                    shouldShow = false;
                }
            }
            
            item.style.display = shouldShow ? 'block' : 'none';
        });
    }

    shuffleArray(array) {
        const newArray = [...array];
        for (let i = newArray.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [newArray[i], newArray[j]] = [newArray[j], newArray[i]];
        }
        return newArray;
    }
}

// Initialize the app when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new FashionRecommendationEngine();
});